# Neural model slot

Put the exported ONNX files and a `contract.json` here. Until `contract.json` exists the demo
shows "neural model not loaded yet" and uses the greedy and local-search solvers.

`contract.json` fields read by `js/model.js`:

```json
{
  "name": "skyroute-pomo-v1",
  "encoder": {"file": "encoder.onnx"},
  "decoder": {"file": "decoder.onnx", "output": "logp", "mask_dtype": "bool"},
  "scales": {"area_km": 10, "time": 240},
  "features": {
    "node": ["is_depot", "x", "y", "demand", "tw_start", "tw_end"],
    "globals": ["wind_x", "wind_y", "n_drones", "usable_wh"],
    "context": ["payload_left", "energy_left", "time_now"]
  }
}
```

Encoder inputs are matched by name: `node_feats [1,N,F]`, `time [1,N,N]`, `globals [1,G]`.
Every encoder output (`emb`, `keys`, ...) is passed to the decoder under the same name.
Decoder inputs are matched by name: `context [1,C]`, `mask [1,N]` (1 = allowed), optional
`cur_idx [1]` (int64, current node), plus any encoder output. The decoder returns `logp [1,N]`.
Node 0 is the depot; choosing it closes the sortie.
