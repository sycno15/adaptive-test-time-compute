# Smaller model check

- DGX storage available before download: about 9.5 TB.
- Downloaded checkpoint: Qwen/Qwen3.5-4B, Apache 2.0, about 9.34 GB on the model repository page and 8.8 GiB on the DGX filesystem.
- Project-local checkpoint path: `models/Qwen3.5-4B` under the DGX `~/Project` folder.
- Isolated run configuration: `configs/qwen35_4b_feasibility.yaml`, with model-specific response-bank, artifact, and result directories.
- A live arithmetic prompt loaded the model and returned the correct answer, `7`.

Three warm generations of the same simple arithmetic question produced 35, 35, and 29 tokens in 1.69 s, 0.79 s, and 0.66 s. This is an informal throughput check, not a benchmark. The earlier 27B one-question example produced 75 tokens in 4.13 s. Those samples suggest the 4B can be faster after warm-up, but a matched multi-question run is needed to quantify the speedup and measure any accuracy loss.

The original Qwen3.5-27B checkpoint, response bank, controller, and smoke results remain intact. Run the 4B experiment with:

```bash
cd ~/Project
.venv/bin/python -m adaptive_compute run --config configs/qwen35_4b_feasibility.yaml
```
