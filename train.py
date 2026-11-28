"""Train the VAST-Sim realism model on trusted labeled WOMD cache-v2 files."""
from pathlib import Path
import argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-cache',required=True);p.add_argument('--val-cache',required=True)
    p.add_argument('--gt-dir',required=True,help='validation GT cache for fast_2025 scoring')
    p.add_argument('--tfrecord-dir',default=None)
    p.add_argument('--config',default=str(Path(__file__).parent/'configs/vast.json'))
    p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--devices',type=int,default=1);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--resume',default=None,help='full VAST training checkpoint, not materialized inference EMA')
    args=p.parse_args()
    from lightning import Trainer,seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from omegaconf import OmegaConf
    from vast.model.vast_model import VASTSim
    from vast.datamodules.scalable_datamodule import MultiDataModule
    seed_everything(args.seed,workers=True)
    root=Path(__file__).resolve().parent;cfg=OmegaConf.load(args.config)
    cfg.action.stats_file=str(root/'assets/womd_stats.yaml')
    cfg.map_processor.map_token_file=str(root/'vast/tokens/map_traj_token5.pkl')
    cfg.initialization.mode='scratch';cfg.initialization.shared_checkpoint=None
    cfg.flow_training_seed=args.seed;cfg.ema.enabled=True;cfg.ema.validate_with_ema=True
    cfg.n_vis_batch=0;cfg.wosac_submission.is_active=False
    data=MultiDataModule(train_batch_size=args.batch_size,val_batch_size=1,test_batch_size=1,
        train_raw_dir=args.train_cache,val_raw_dir=args.val_cache,test_raw_dir=args.val_cache,
        val_tfrecords_splitted=args.tfrecord_dir,val_gt_scenario_dir=args.gt_dir,
        shuffle=True,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0,train_max_num=128)
    model=VASTSim(cfg)
    callback=ModelCheckpoint(dirpath=Path(args.output)/'checkpoints',monitor='val_closed/rmm',mode='max',save_top_k=1,save_last=True)
    trainer=Trainer(default_root_dir=args.output,accelerator='gpu',devices=args.devices,
        strategy='ddp_find_unused_parameters_true' if args.devices>1 else 'auto',
        max_epochs=args.epochs,callbacks=[callback],logger=False,gradient_clip_val=1.0)
    trainer.fit(model,datamodule=data,ckpt_path=args.resume)
if __name__=='__main__':main()
