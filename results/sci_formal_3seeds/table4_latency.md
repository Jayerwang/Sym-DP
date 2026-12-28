# Table 4: Onboard Deployment Complexity & Single-Frame Inference Latency (Batch=1)

| Device | Model | Deploy Params | Latency (ms/step) | Max Control Rate (Hz) |
| --- | --- | ---: | ---: | ---: |
| cuda | original_dp_raw | 514,496 | 0.353 | 2830.0 |
| cuda | e3b_sym_antistall_raw | 514,496 | 0.356 | 2806.4 |
| cuda | e3b_sym_antistall_TCMCv2 | 514,496 | 0.788 | 1268.7 |
| cpu | original_dp_raw | 514,496 | 0.244 | 4094.9 |
| cpu | e3b_sym_antistall_raw | 514,496 | 0.259 | 3855.8 |
| cpu | e3b_sym_antistall_TCMCv2 | 514,496 | 0.557 | 1795.4 |
