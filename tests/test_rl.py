"""Learned-policy stack: env parity with `evaluate`, masks, model, training, data, ONNX."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skyroute import DroneSpec, GeneratorConfig, Instance, evaluate, generate  # noqa: E402
from skyroute.rl.data import (  # noqa: E402
    InstancePool,
    instance_from_arrays,
    load_shards,
    write_shards,  # noqa: E402
)
from skyroute.rl.env import Batch, DroneEnv  # noqa: E402
from skyroute.rl.model import ModelConfig, Policy, features, pomo_loss  # noqa: E402

TINY = ModelConfig(hidden=32, heads=4, layers=2, ffn=64)

CONFIGS = [
    GeneratorConfig(n_customers=10),
    GeneratorConfig(n_customers=10, layout="clustered"),
    # tight: one drone, short horizon, small battery -> failures and long hover waits
    GeneratorConfig(n_customers=12, n_drones=1, horizon=120.0, tw_width=(5.0, 20.0),
                    drone=DroneSpec(battery_wh=150.0)),
    GeneratorConfig(n_customers=8, n_drones=3, demand=(0.1, 0.6), max_wind_frac=0.6),
]


def instance_groups():
    return [[generate(cfg, 10_000 + 7 * i + s) for s in range(3)]
            for i, cfg in enumerate(CONFIGS)]


GROUPS = instance_groups()


def run(env: DroneEnv, choose, gen):
    env.step(env.pomo_start())
    steps = 0
    while not env.all_done:
        env.step(choose(env, gen))
        steps += 1
        assert steps < 10 * env.N
    return env


def random_choice(env, gen):
    w = env.mask.double() * torch.rand(env.mask.shape, generator=gen, dtype=torch.float64)
    return (w + 1e-12 * env.mask).argmax(-1)


def nearest_choice(env, gen):
    t = env.time[env.bi, env.cur].clone()
    t[..., 0] = 1e9  # go home only when nothing else is allowed
    t[~env.mask] = float("inf")
    return t.argmin(-1)


def check_parity(insts, env):
    n_ok = n_fail = 0
    for b, inst in enumerate(insts):
        for p in range(env.P):
            ev = evaluate(inst, env.to_solution(inst, b, p))
            ok = not bool(env.failed[b, p])
            assert ok == ev.feasible, ev.violations
            assert abs(float(env.flight[b, p]) - ev.flight_min) < 1e-4
            if ok:
                assert abs(float(env.energy[b, p]) - ev.energy_wh) < 1e-4
                n_ok += 1
            else:
                miss = [v for v in ev.violations if v.startswith("customers not served")]
                assert miss and miss[0].count(",") + 1 == int(env.unserved[b, p])
                n_fail += 1
    return n_ok, n_fail


@pytest.mark.parametrize("gi", range(len(GROUPS)))
@pytest.mark.parametrize("choose", [random_choice, nearest_choice])
def test_env_matches_evaluate(gi, choose):
    insts = GROUPS[gi]
    gen = torch.Generator().manual_seed(gi)
    env = run(DroneEnv(Batch.from_instances(insts), pomo=8), choose, gen)
    assert env.done.all()
    n_ok, n_fail = check_parity(insts, env)
    assert n_ok + n_fail == len(insts) * env.P
    if gi != 2:  # group 2 is tight on purpose: random rollouts may all fail there
        assert n_ok > 0


def test_masks_only_allow_feasible_actions():
    # many random rollouts: every one ends complete-and-feasible or explicitly FAILED
    gen = torch.Generator().manual_seed(1)
    total_fail = 0
    for insts in GROUPS:
        env = run(DroneEnv(Batch.from_instances(insts), pomo=8), random_choice, gen)
        total_fail += check_parity(insts, env)[1]
        assert bool(((env.reward < 0) & torch.isfinite(env.reward)).all())
    assert total_fail >= 0


def test_failed_rollout_penalised():
    inst = generate(CONFIGS[2], 10_100)
    env = DroneEnv(Batch.from_instances([inst]), pomo=8)
    run(env, random_choice, torch.Generator().manual_seed(3))
    pen = env.penalty[0] * env.unserved[0].double()
    expect = -(env.flight[0] + torch.where(env.failed[0], pen, torch.zeros_like(pen)))
    assert torch.allclose(env.reward[0], expect)


def test_hand_checked_wait_and_jit():
    # depot (0,0), customers 3 km and 7 km east, no wind: flight time = distance
    inst = Instance(depot=(0, 0), customers=[[3, 0], [7, 0]], demand=[1.0, 0.5],
                    tw=[[10, 100], [30, 100]], n_drones=1)
    env = DroneEnv(Batch.from_instances([inst]), pomo=1)
    for a in (1, 2, 0):
        env.step(torch.tensor([[a]]))
    assert env.all_done and not bool(env.failed[0, 0])

    def P(m):
        return 70.7 * (2 + m) ** 1.5

    energy = (P(1.5) * 4 + P(0.5) * (4 + 15 + 1) + P(0.0) * 7) / 60
    assert float(env.energy[0, 0]) == pytest.approx(energy)
    assert float(env.flight[0, 0]) == pytest.approx(14.0)
    assert float(env.ready[0, 0, 0]) == pytest.approx(30 + 1 + 7 + 5)


def test_model_shapes():
    insts = GROUPS[0]
    batch = Batch.from_instances(insts)
    node, edge, glob = features(batch, aug=8)
    B, N = len(insts), insts[0].n + 1
    assert node.shape == (8 * B, N, 10) and edge.shape == (8 * B, N, N, 2)
    assert glob.shape == (8 * B, 4)
    # augmentation keeps coordinates in the unit box and preserves wind speed
    assert float(node[..., :2].min()) >= -1e-6 and float(node[..., :2].max()) <= 1 + 1e-6
    w = glob[:, :2].view(8, B, 2).norm(dim=-1)
    assert torch.allclose(w, w[:1].expand_as(w), atol=1e-6)
    policy = Policy(TINY)
    emb, gk, gv, lk, mean = policy.encode(batch, aug=8)
    assert emb.shape == (8 * B, N, 32) and mean.shape == (8 * B, 32)
    r = policy.rollout(batch, pomo=6, decode="sample", aug=8)
    assert r.reward.shape == (8 * B, 6) and r.logp.shape == (8 * B, 6)
    assert torch.isfinite(r.logp).all() and r.logp.requires_grad
    g = policy.rollout(batch, pomo=100, decode="greedy")
    assert g.reward.shape == (B, insts[0].n)


def test_training_step_runs():
    torch.manual_seed(0)
    batch = Batch.from_instances(GROUPS[1])
    policy = Policy(TINY)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in policy.parameters()]
    loss = pomo_loss(policy.rollout(batch, pomo=8))
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    assert any(not torch.equal(a, p) for a, p in zip(before, policy.parameters(), strict=True))


def test_overfit_single_instance():
    torch.manual_seed(0)
    inst = generate(GeneratorConfig(n_customers=8), 10_200)
    batch = Batch.from_instances([inst] * 8)
    policy = Policy(TINY)
    opt = torch.optim.Adam(policy.parameters(), lr=2e-3)

    def score():
        torch.manual_seed(123)
        with torch.no_grad():
            return float(policy.rollout(batch, pomo=8).reward.mean())

    start = score()
    for _ in range(50):
        loss = pomo_loss(policy.rollout(batch, pomo=8))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    end = score()
    assert end > start + 0.01 * abs(start), (start, end)


def test_shards_and_subsampled_pool(tmp_path):
    cfg = GeneratorConfig(n_customers=14)
    write_shards(tmp_path / "pool", cfg, 0, 4, shard_size=2, workers=1, dtype=np.float64,
                 verbose=False)
    with pytest.raises(ValueError):
        write_shards(tmp_path / "bad", cfg, 8_990, 20, workers=1)
    a = load_shards(tmp_path / "pool")
    assert list(a["seeds"]) == [0, 1, 2, 3]
    inst = instance_from_arrays(a, 2, cfg.drone)
    np.testing.assert_allclose(inst.routing.time, generate(cfg, 2).routing.time)

    pool = InstancePool(tmp_path / "pool")
    batch = pool.sample(5, 9, generator=torch.Generator().manual_seed(0))
    assert batch.time.shape == (5, 10, 10) and batch.demand[:, 0].eq(0).all()
    assert batch.n_drones.eq(3).all()  # default_fleet(9)
    # a customer subset has the same fastest paths as the instance rebuilt from scratch
    write_shards(tmp_path / "one", cfg, 3, 1, workers=1, dtype=np.float64, verbose=False)
    one = InstancePool(tmp_path / "one")
    b1 = one.sample(1, 9, generator=torch.Generator().manual_seed(1))
    full = generate(cfg, 3)
    sub = Instance(depot=b1.coords[0, 0].numpy(), customers=b1.coords[0, 1:].numpy(),
                   demand=b1.demand[0, 1:].numpy(), tw=b1.tw[0, 1:].numpy(),
                   zones=full.zones, wind=full.wind, drone=cfg.drone)
    np.testing.assert_allclose(sub.routing.time, b1.time[0].numpy(), atol=1e-6)
    env = DroneEnv(batch, pomo=4)
    run(env, random_choice, torch.Generator().manual_seed(0))
    assert env.done.all()


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from skyroute.rl.export_onnx import export

    torch.manual_seed(0)
    policy = Policy(TINY)
    c = export(policy, tmp_path, Batch.from_instances(GROUPS[0][:2]))
    v = c["verification"]
    assert v["encoder_max_abs_err"] < 1e-4 and v["decoder_max_abs_err"] < 1e-4
    assert (tmp_path / "encoder.onnx").exists() and (tmp_path / "contract.json").exists()


def test_masks_admit_greedy_baseline_solutions():
    # masks are not stricter than `evaluate`: a feasible heuristic solution, replayed in the
    # order its sorties depart, is legal action by action and gives the same flight time
    baselines = pytest.importorskip("skyroute.baselines")
    from skyroute.solution import simulate_sortie

    checked = 0
    for s in range(3):
        inst = generate(GeneratorConfig(n_customers=20), 10_300 + s)
        sol = baselines.solve_greedy(inst)
        ev = evaluate(inst, sol)
        if not ev.feasible:
            continue
        seq = []
        for k, drone in enumerate(sol.routes):
            ready = 0.0
            for sortie in drone:
                seq.append((ready, k, sortie))
                ready = simulate_sortie(inst, sortie, ready).land + inst.drone.swap_min
        env = DroneEnv(Batch.from_instances([inst]), pomo=1)
        for _, _, sortie in sorted(seq, key=lambda x: (x[0], x[1])):
            for c in [*sortie, 0]:
                env.step(torch.tensor([[c]]))
        assert env.all_done and not bool(env.failed[0, 0])
        assert float(env.flight[0, 0]) == pytest.approx(ev.flight_min, abs=1e-6)
        checked += 1
    assert checked > 0


def test_warm_start_loads_weights_only(tmp_path):
    """init_from starts a fresh run (step 0, new optimizer) from another run's model weights."""
    import json
    from pathlib import Path

    from skyroute.rl.train import load_config, train

    cfg_path = Path(__file__).resolve().parents[1] / "train" / "configs" / "smoke.json"
    cfg = load_config(cfg_path)
    cfg["pools"][0]["dir"] = str(tmp_path / "shards")
    cfg["curriculum"] = [{"n": 8, "steps": 2}]
    cfg["val"]["every"] = 0
    cfg["workers"] = 1
    first = tmp_path / "a"
    train(cfg, first, root=str(tmp_path))
    ck = torch.load(first / "ckpt_last.pt", weights_only=False)
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["init_from"] = str(first / "ckpt_last.pt")
    cfg2["curriculum"] = [{"n": 8, "steps": 1}]
    cfg2["lr"] = 0.0  # the one step cannot change the weights, so they must equal the init
    second = tmp_path / "b"
    res = train(cfg2, second, root=str(tmp_path))
    assert res["step"] == 1
    ck2 = torch.load(second / "ckpt_last.pt", weights_only=False)
    for k, v in ck["model"].items():
        assert torch.equal(v, ck2["model"][k])
