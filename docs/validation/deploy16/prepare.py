"""Add route, graph-window and packed-weight diagnostics to a disposable release."""
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
tools = Path(__file__).resolve().parents[1]
assert root != tools.parents[1]
for script in ("expert-padding/survey.py", "decode-first/mark.py"):
    subprocess.run([sys.executable, str(tools/script), str(root)], check=True)

def edit(path, old, new):
    p = root / "src" / path
    s = p.read_text()
    assert s.count(old) == 1, old
    p.write_text(s.replace(old, new))

edit("model.cu", 'if (selected && observed > 0) nvtxRangePushA("steady16");', '''
            if (selected && observed > 0) {
                std::ofstream marker(std::string(std::getenv("PAD_DIR")) + "/marked.tsv", std::ios::app);
                marker << survey_headers.size() << '\\n';
                nvtxRangePushA("steady16");
            }''')
edit("layer.cu", '#include "layer.h"', '#include "layer.h"\n#include <fstream>\n#include <cstdlib>')
edit("layer.cu", '        device->table.upload(&view);', '''
        std::ofstream sizes(std::string(std::getenv("PAD_DIR")) + "/weights.tsv", std::ios::app);
        constexpr unsigned tiles = mc26::HIDDEN_SIZE * mc26::EXPERT_INTERMEDIATE_SIZE / 256;
        std::vector<unsigned short> headers(tiles);
        for (unsigned e = 0; e < experts_.size(); ++e) {
            for (const auto matrix : {view.gate[e], view.up[e], view.down[e]}) {
                cuda_ops::check(cudaMemcpy(headers.data(), matrix.base, 2*tiles,
                                           cudaMemcpyDeviceToHost), "inspect expert headers");
                const auto raw = std::count(headers.begin(), headers.end(), 65535);
                sizes << layer_idx << ' ' << e << ' ' << tiles*(384+2) + raw*128 << '\\n';
            }
        }
        device->table.upload(&view);''')
