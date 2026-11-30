void check_recycled_logits() {
    Model::LogitTransfer pool;
    for (std::size_t rows = 1; rows <= 8; ++rows) {
        Tensor logits = pool.acquire_output(8);
        logits.fill(-13.25f);
        pool.reusable_outputs.push_back(std::move(logits));
        auto reused = pool.acquire_output(8);
        const auto written = rows*mc26::VOCAB_SIZE;
        std::fill(reused.data(), reused.data()+written, 37.0f);
        Model::LogitTransfer::clear_unused_rows(reused, rows);
        for (std::size_t i = 0; i < reused.size(); ++i)
            check(reused[i] == (i < written ? 37.0f : 0.0f), "recycled generated or unused row");
        pool.reusable_outputs.push_back(std::move(reused));
    }
    std::puts("PASS pooled output and early EOS padding for lengths 1 through 8");
}
