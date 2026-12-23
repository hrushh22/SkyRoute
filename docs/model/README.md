# Neural model slot

This folder holds the exported n=50 policy (`encoder.onnx`, `decoder_step.onnx`, `contract.json`, 5.5 MB). If `contract.json` is missing the demo shows "neural model not loaded yet" and uses the greedy and local-search solvers.

To enable the neural solver, export a checkpoint here:

```
python -m skyroute.rl.export_onnx --checkpoint ckpt_best.pt --out docs/model
```

This writes `encoder.onnx`, `decoder_step.onnx` and `contract.json` (feature formulas, context
order, the 8 symmetry matrices and the environment rules). `js/model.js` loads them with
onnxruntime-web and runs the environment loop itself (`js/neuralenv.js`, a port of
`skyroute/rl/env.py`): it builds the encoder inputs `node [B,N,10]`, `edge [B,N,N,2]`,
`glob [B,4]` once, then per step the decoder inputs `cur`, `ctx [B,R,7]` and the feasibility
`mask [B,R,N]`; action 0 closes the sortie. Decoding is greedy POMO multi-start (one rollout per
first customer, up to 32); x8 symmetry augmentation is available but off by default.

Model files are large; keep them out of git and publish them with the Pages build or the
Hugging Face Hub. To test an export without copying it here, serve the folder (with CORS) and
open `test.html?model=http://localhost:PORT/`.
