import hydra
from copy import deepcopy
from hydra.utils import instantiate
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.utilities.model_summary import ModelSummary

from brats2d.utils import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    seed_everything(cfg.seed, workers=True)

    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)
    logger = instantiate(cfg.logging.logger)

    if hasattr(logger, "experiment"):
        logger.experiment.config.update(
            {"model_target": cfg.model._target_}, allow_val_change=True
        )
        logger.experiment.config.update(
            OmegaConf.to_container(cfg, resolve=True), allow_val_change=True
        )

    cpu_model = deepcopy(model).to("cpu")
    print(ModelSummary(cpu_model, max_depth=5))

    trainer = instantiate(cfg.trainer, logger=logger)
    ckpt_path = cfg.get("ckpt_path", None)
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
