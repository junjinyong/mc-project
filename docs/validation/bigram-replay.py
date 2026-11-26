"""Score request-local next-token guesses against a completed model run."""
import argparse
import csv
import random
import struct
import sys
from collections import Counter
from heapq import heapreplace
from math import comb
from pathlib import Path
from typing import NamedTuple


EOS_TOKEN = 32000  # mc26::EOS_TOKEN_ID in include/config.h


def unpack(source, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(source.read(layout.size))


def read_prompts(path):
    with path.open("rb") as source:
        count, limit = unpack(source, "II")
        prompts = []
        for _ in range(count):
            (length,) = unpack(source, "I")
            if not 0 < length <= limit:
                raise ValueError("Invalid prompt length")
            prompts.append(unpack(source, f"{length}i"))
        if source.read(1):
            raise ValueError("Unexpected trailing prompt data")
    return prompts


def read_generated(path):
    # A compact transcript keeps the original header, tokens and input indices.
    # The ordinary evaluator output also contains FP32 logits before the indices.
    with path.open("rb") as source:
        count, limit, vocab = unpack(source, "III")
        lengths = unpack(source, f"{count}I")
        generated = []
        for length in lengths:
            if not 0 < length <= limit:
                raise ValueError("Invalid generated length")
            row = unpack(source, f"{limit}i")[:length]
            if any(token < 0 or token >= vocab for token in row):
                raise ValueError("Invalid generated token")
            generated.append(row)
        compact_bytes = source.tell() + 8 + 8 * count
        logits_bytes = 4 * count * limit * vocab
        size = path.stat().st_size
        if size == compact_bytes + logits_bytes:
            source.seek(logits_bytes, 1)
        elif size != compact_bytes:
            raise ValueError("Expected indexed evaluator output or compact transcript")
        if source.read(8) != b"MC26IDX1":
            raise ValueError("Missing original input indices")
        indices = unpack(source, f"{count}Q")
    return limit, list(zip(indices, generated))


class Guess(NamedTuple):
    proposed: bool
    correct: bool
    in_seen_successors: bool
    correct_pair_in_prompt: bool


def predict(context, policy):
    successors = [b for a, b in zip(context, context[1:]) if a == context[-1]]
    if not successors:
        return None, successors
    if policy == "latest":
        return successors[-1], successors
    # In a frequency tie the most recent transition wins.
    return Counter(reversed(successors)).most_common(1)[0][0], successors


def score_request(prompt, generated, policy):
    # Prefill already produced generated[0]. Make each guess before revealing its label.
    context = [*prompt, generated[0]]
    prompt_pairs = set(zip(prompt, prompt[1:]))
    steps = []
    for actual in generated[1:]:
        candidate, successors = predict(context, policy)
        correct = candidate == actual
        steps.append(Guess(candidate is not None, correct, actual in successors,
                           correct and (context[-1], candidate) in prompt_pairs))
        context.append(actual)
    return steps


def summarize(writer, policy, traces, limit):
    eligible, replayed = [], []
    calls = bonus = benefited = 0
    for steps in traces:
        # The last permitted generation slot cannot yield a bonus token.
        eligible.extend(steps[:max(0, limit - 2)])
        pos = 0
        prior_bonus = bonus
        while pos < len(steps):
            calls += 1
            if pos < limit - 2:
                guess = steps[pos]
                replayed.append(guess)
                if guess.correct and pos + 1 < len(steps):
                    bonus += 1
                    pos += 1
            pos += 1
        benefited += bonus > prior_bonus
    baseline = sum(map(len, traces))
    if baseline != calls + bonus:
        raise ValueError("Invalid speculative replay accounting")
    for name, events, extra in (
        ("all_post_prefill", [event for steps in traces for event in steps], [""] * 3),
        ("eligible_positions", eligible, [""] * 3),
        ("sequential_replay", replayed, [calls, bonus, benefited]),
    ):
        writer.writerow([policy, name, len(traces), baseline, len(events),
                         sum(e.proposed for e in events), sum(e.correct for e in events),
                         sum(e.in_seen_successors for e in events),
                         sum(e.correct_pair_in_prompt for e in events), *extra])


def draft_block(confirmed, count):
    context = list(confirmed)
    draft = []
    for _ in range(count):
        token, _ = predict(context, "latest")
        if token is None:
            break
        draft.append(token)
        if token == EOS_TOKEN:
            break
        context.append(token)
    return draft


def copy_prompt_span(prompt, anchor, count):
    # Find the latest anchor that actually has a successor in the original prompt.
    for i in range(len(prompt) - 2, -1, -1):
        if prompt[i] == anchor:
            span = prompt[i + 1:i + 1 + count]
            return span[:span.index(EOS_TOKEN) + 1] if EOS_TOKEN in span else span
    return ()


def verified_blocks(prompt, generated, limit, width, source):
    confirmed = [*prompt, generated[0]]
    pos = 1
    while pos < len(generated):
        # Reserve a position for the target's correction or bonus token.
        count = min(width - 1, limit - pos - 1)
        if source == "prompt-span":
            draft = copy_prompt_span(prompt, confirmed[-1], count)
        else:
            history = confirmed[len(prompt):] if source == "generated-bigram" else confirmed
            draft = draft_block(history, count)
        accepted = 0
        for guess, actual in zip(draft, generated[pos:]):
            if guess != actual:
                break
            accepted += 1
        yield pos, draft, accepted
        end = min(pos + accepted + 1, len(generated))
        confirmed.extend(generated[pos:end])
        pos = end


def replay_blocks(prompt, generated, limit, width):
    for _, draft, accepted in verified_blocks(prompt, generated, limit, width, "local-bigram"):
        yield len(draft) + 1, accepted


def summarize_widths(writer, prompts, generated, limit):
    writer.writerow(["width_cap", "requests", "ordinary_decode_steps", "verification_passes",
                     "target_positions", "passes_by_actual_width", "full_width_prefix_survivors"])
    baseline = sum(len(row) - 1 for _, row in generated)
    for cap in range(1, max(2, limit)):
        widths = Counter()
        full_width_matches = Counter()
        for index, row in generated:
            for width, accepted in replay_blocks(prompts[index], row, limit, cap):
                widths[width] += 1
                if width == cap:
                    full_width_matches[accepted] += 1
        # Depth zero counts every full-width proposal, depth k requires k leading matches.
        survivors = [sum(n for accepted, n in full_width_matches.items() if accepted >= k)
                     for k in range(cap)]
        writer.writerow([cap, len(generated), baseline, sum(widths.values()),
                         sum(width * n for width, n in widths.items()),
                         ",".join(str(widths[w]) for w in range(1, cap + 1)),
                         ",".join(map(str, survivors))])


def summarize_batches(writer, prompts, generated, limit, slots):
    # All requests are ready after prefill. One pass occupies a slot for one round.
    if slots < 1 or not generated:
        raise ValueError("Batch replay needs at least one slot and one request")
    count = len(generated)
    slots = min(slots, count)
    trials = 256
    writer.writerow(["width_cap", "slots", "requests", "max_request_passes",
                     "requests_at_max", "prob_batch_reaches_max", "permutations",
                     "mean_rounds_fixed", "mean_rounds_fifo_refill"])
    for cap in range(1, max(2, limit)):
        work = [sum(1 for _ in replay_blocks(prompts[i], row, limit, cap)) for i, row in generated]
        longest = max(work)
        slow = work.count(longest)
        probability = 1 - comb(count - slow, slots) / comb(count, slots)
        rng = random.Random(0)
        fixed_rounds = refill_rounds = 0
        for _ in range(trials):
            queue = rng.sample(work, count)
            fixed_rounds += sum(max(queue[i:i + slots]) for i in range(0, count, slots))
            # Assign the queue head to the first slot that becomes free.
            finish = [0] * slots
            for duration in queue:
                heapreplace(finish, finish[0] + duration)
            refill_rounds += max(finish)
        writer.writerow([cap, slots, count, longest, slow, f"{probability:.8f}", trials,
                         f"{fixed_rounds / trials:.5f}", f"{refill_rounds / trials:.5f}"])


def contains_span(tokens, span):
    return any(tokens[i:i + len(span)] == span for i in range(len(tokens) - len(span) + 1))


def summarize_sources(writer, prompts, generated, limit):
    # Sorting puts a prompt immediately before a duplicate or a longer prefix match, if any.
    ordered = sorted(prompts)
    prefix_pair = any(a == b[:len(a)] for a, b in zip(ordered, ordered[1:]))
    writer.writerow(["catalogue_prompts", "has_whole_prompt_prefix_pair", "requests", "ordinary_decode_steps"])
    writer.writerow([len(prompts), int(prefix_pair), len(generated), sum(len(row) - 1 for _, row in generated)])
    writer.writerow([])
    fields = ["target_positions", "accepted_tokens", "accepted_pair_in_prompt",
              "accepted_pair_new_to_history", "accepted_triple_new_to_history",
              "fully_accepted_at_cap", "fully_accepted_span_in_prompt", "fully_accepted_span_new_at_start"]
    writer.writerow(["width_cap", "source", "passes", "requests_with_same_pass_count_as_local_bigram", *fields])
    for cap in range(2, min(4, limit - 1) + 1):
        local_passes = []
        for source in ("local-bigram", "prompt-span", "generated-bigram"):
            totals = Counter()
            passes = []
            for index, row in generated:
                prompt = prompts[index]
                request_passes = 0
                for pos, draft, accepted in verified_blocks(prompt, row, limit, cap, source):
                    request_passes += 1
                    totals["target_positions"] += 1 + len(draft)
                    totals["accepted_tokens"] += accepted
                    for j in range(pos, pos + accepted):
                        history = prompt + row[:j]
                        pair = (history[-1], row[j])
                        totals["accepted_pair_in_prompt"] += contains_span(prompt, pair)
                        totals["accepted_pair_new_to_history"] += not contains_span(history, pair)
                        triple = (history[-2], history[-1], row[j])
                        totals["accepted_triple_new_to_history"] += not contains_span(history, triple)
                    if accepted == cap - 1:
                        totals["fully_accepted_at_cap"] += 1
                        span = row[pos - 1:pos + accepted]
                        totals["fully_accepted_span_in_prompt"] += contains_span(prompt, span)
                        totals["fully_accepted_span_new_at_start"] += not contains_span(prompt + row[:pos], span)
                passes.append(request_passes)
            if source == "local-bigram":
                local_passes = passes
            same = sum(a == b for a, b in zip(passes, local_passes))
            writer.writerow([cap, source, sum(passes), same, *(totals[key] for key in fields)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="an indexed model output or compact transcript")
    parser.add_argument("--inputs", type=Path, default=Path("/mc/project-data/inputs.bin"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--width-sweep", action="store_true",
                      help="replay chained latest-successor drafts at each verification width")
    mode.add_argument("--batch-slots", type=int, metavar="N",
                      help="compare fixed groups and FIFO refill with N active requests")
    mode.add_argument("--source-comparison", action="store_true",
                      help="compare prompt copying and request-local bigrams and locate accepted spans")
    args = parser.parse_args()
    prompts = read_prompts(args.inputs)
    limit, generated = read_generated(args.output)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if args.source_comparison:
        summarize_sources(writer, prompts, generated, limit)
        return
    if args.batch_slots is not None:
        summarize_batches(writer, prompts, generated, limit, args.batch_slots)
        return
    if args.width_sweep:
        summarize_widths(writer, prompts, generated, limit)
        return
    writer.writerow(["policy", "population", "requests", "baseline_decode_steps", "opportunities",
                     "proposals", "hits", "any_seen_successor_hits", "hits_with_pair_in_prompt",
                     "replay_decode_steps", "bonus_tokens", "requests_with_bonus"])
    for policy in ("latest", "most_frequent"):
        traces = [score_request(prompts[index], row, policy) for index, row in generated]
        summarize(writer, policy, traces, limit)


if __name__ == "__main__":
    main()
