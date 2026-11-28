"""Export a trusted VAST training checkpoint as a portable EMA inference checkpoint."""
from pathlib import Path
import argparse
import tempfile


def validate_ema(parameters, ema):
    """Reject missing parameters, malformed tensors and stale/incomplete EMA state."""
    import torch
    shadow = ema.get("shadow", {})
    if set(parameters) != set(shadow):
        raise ValueError("EMA parameter set does not match the full VAST-Sim model")
    for name, parameter in parameters.items():
        value = shadow[name]
        if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                or value.dtype != parameter.dtype or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid EMA tensor: {name}")


def export(source, destination):
    import torch
    from omegaconf import OmegaConf
    from vast.contracts import ARCHITECTURE
    from vast.utils.ema import materialize_ema_state_dict

    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    # Lightning training checkpoints contain OmegaConf objects: trusted files only.
    payload = torch.load(source, map_location="cpu", weights_only=False)
    cfg = payload["hyper_parameters"]["model_config"]
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    cfg = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    if cfg.get("architecture_version") != ARCHITECTURE:
        raise ValueError("Checkpoint is not the supported VAST-Sim architecture")
    if payload.get("delivery", {}).get("weights") == "ema_materialized":
        raise ValueError("Checkpoint is already materialized; do not apply EMA twice")
    ema = payload.get("afm_ema", {})
    if not ema.get("shadow") or ema.get("num_updates", 0) < 1:
        raise ValueError("A trained EMA state is required")
    from vast.model.vast_model import VASTSim
    from vast.contracts import EXPECTED_PARAMETERS
    root = Path(__file__).resolve().parent
    check_cfg = OmegaConf.create(cfg)
    check_cfg.action.stats_file = str(root / "assets/womd_stats.yaml")
    check_cfg.map_processor.map_token_file = str(root / "vast/tokens/map_traj_token5.pkl")
    check_cfg.encoder.mamba.execution_backend = "torch_reference"
    check_cfg.flow.execution_backend = "torch_reference"
    check_cfg.initialization.mode = "scratch"
    check_cfg.initialization.shared_checkpoint = None
    check_cfg.ema.enabled = False
    model = VASTSim(check_cfg)
    parameters = dict(model.named_parameters())
    if sum(p.numel() for p in parameters.values()) != EXPECTED_PARAMETERS:
        raise ValueError("Checkpoint does not use the supported VAST-Sim dimensions")
    model._validate_checkpoint_statistics(payload)
    model.load_state_dict(payload["state_dict"], strict=True)
    validate_ema(parameters, ema)
    state = materialize_ema_state_dict(payload["state_dict"], ema)
    cfg["action"]["stats_file"] = "assets/womd_stats.yaml"
    cfg["map_processor"]["map_token_file"] = "vast/tokens/map_traj_token5.pkl"
    cfg["initialization"]["shared_checkpoint"] = None
    cfg["initialization"]["mode"] = "scratch"
    result = {"state_dict": state, "hyper_parameters": {"model_config": cfg},
              "architecture_version": ARCHITECTURE,
              "afm_statistics": payload["afm_statistics"],
              "epoch": payload.get("epoch"), "global_step": payload.get("global_step"),
              "delivery": {"weights": "ema_materialized", "model": "VAST-Sim"}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(result, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(export(args.input, args.output))


if __name__ == "__main__":
    main()
