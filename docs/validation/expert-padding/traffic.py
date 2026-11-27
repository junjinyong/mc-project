"""Keep per-kernel counters and independent, uninstrumented CUDA-event times."""
from pathlib import Path
import csv
import re
import sys

path = Path(sys.argv[1])
with (path/"counters.tsv").open("w") as cout, (path/"fixed-times.tsv").open("w") as tout:
    counters, times = [csv.writer(f, delimiter="\t", lineterminator="\n") for f in (cout,tout)]
    counters.writerow("job mode rows kernel duration_ns dram_read_B dram_write_B L2_read_sector_B L2_write_sector_B".split())
    times.writerow("job mode rows active_experts whole_MoE_us".split())
    for folder in map(Path,sys.argv[2:]):
        job=folder.name.split("-")[-1]
        for p in sorted(folder.glob("*.csv")):
            mode,width=p.stem.split("-")
            with p.open() as f:
                rows=[r for r in csv.DictReader(f) if r['ID'].isdigit()]
            assert len(rows)==5
            for op,r in zip(('pack','gate_up','activate','down','combine'),rows):
                counters.writerow([job,mode,width,op,r['gpu__time_duration.sum'],r['dram__bytes_read.sum'],
                                   r['dram__bytes_write.sum'],int(r['lts__t_sectors_op_read.sum'])*32,
                                   int(r['lts__t_sectors_op_write.sum'])*32])
            measured=re.fullmatch(r"rows (\d+) experts (\d+) grouped projections ([\d.]+) us\s*",p.with_suffix('.time').read_text())
            assert measured and measured[1]==width
            times.writerow([job,mode,width,measured[2],measured[3]])
