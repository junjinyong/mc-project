"""Add CPU observation points to a disposable copy of the release model implementation."""
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1]).resolve()
fixture = Path(__file__).resolve().parent
assert out.is_relative_to(fixture.parents[2]/"obj/validation/dec7/host")
out.mkdir(exist_ok=True,parents=True)
s = subprocess.check_output(["git","show","52a4a54:src/model.cu"],text=True)
def edit(old,new):
    global s
    assert s.count(old)==1, old
    s=s.replace(old,new)
edit('#include <utility>','#include <utility>\n#include "host.h"')
edit('    bind_local_gpu();','    bind_local_gpu();\n    host_history::setup();')
edit('    std::vector<std::vector<int>> generated;',
     '    host_history::submitted(id,tokens);\n    std::vector<std::vector<int>> generated;')
edit('        if (source == entries.end()) return;',
     '        if (source == entries.end()) return;\n        host_history::prefix(request.slot,longest,source->prompt);')
edit('    while (queue.take(limit, inputs, ids)) {','''    int order=-1;
    while (queue.take(limit, inputs, ids)) {
        ++order;
        const int first_count=ids.size();
        host_history::map(worker,order,0,ids,inputs);''')
edit('                    ids.insert(ids.end(), late_ids.begin(), late_ids.end());','''                {
                    host_history::map(worker,order,first_count,late_ids,incoming);
                    ids.insert(ids.end(), late_ids.begin(), late_ids.end());
                }''')
edit('                send_prompts(worker, incoming, refill_tag);','''                host_history::map(worker,order,first_count,late_ids,incoming);
                send_prompts(worker, incoming, refill_tag);''')
edit('    std::size_t next_slot = 0;','    ++host_history::batch;\n    std::size_t next_slot = 0;')
edit('            packed_rows += input.size();','''            host_history::add(next_slot,initial,input);
            packed_rows += input.size();''')
edit('                    complete(req.slot,','''                    host_history::completed(req.slot,req.generated);
                    complete(req.slot,''')
(out/'model.cu').write_text(s)
