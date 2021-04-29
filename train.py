import argparse
import importlib
import os
import torch
import random
import numpy as np
from dataset import make_fold, BmsDataset, null_collate, FixNumSampler
from utils import load_tokenizer
from trainer import PytorchTrainer
from models.tnt_transfomer import Net as NetA
from models.timm_transfomer import Net as NetB
from models.multiencoder_transfomer import Net as NetC


#************************************************
seed = 2021
def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True

seed_everything(seed)
device = torch.device('cuda')

#************************************************
import torch.cuda.amp as amp

if 0:
    class AmpNet(NetC):
        @torch.cuda.amp.autocast()
        def forward(self, *args):
            return super(AmpNet, self).forward(*args)

else:
    class AmpNet(NetB):
        @torch.cuda.amp.autocast()
        def forward(self, *args):
            return super(AmpNet, self).forward(*args)


def main(args):
    config = importlib.import_module(f"configs.{args.config}")

    train_df, valid_df = make_fold("train-%d" % args.fold_num, img_size=None)
    if 0:
        # Debug
        train_df = train_df[:200]
        valid_df = valid_df[:200]

        train_df = train_df.reset_index(drop=True)
        valid_df = valid_df.reset_index(drop=True)
    tokenizer = load_tokenizer()

    train_dataset = BmsDataset(train_df,tokenizer, config.train_transforms)
    valid_dataset = BmsDataset(valid_df,tokenizer, config.valid_transforms)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler = torch.utils.data.RandomSampler(train_dataset),
        batch_size=config.batch_size,
        drop_last=True,
        num_workers=8,
        pin_memory=True,
        collate_fn=null_collate,
    )

    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        #sampler=SequentialSampler(valid_dataset),
        sampler=FixNumSampler(valid_dataset, 5_000), #200_000
        batch_size=32,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=null_collate,
    )
    
    net = AmpNet(net_type=config.net_type).cuda()
    runner = PytorchTrainer(model=net, device=device, config=config)

    # if os.path.exists(f"result/{args.config}/last-checkpoint.bin") and 1:
    #     runner.load("result/{args.config}/last-checkpoint.bin", False)
    
    runner.fit(train_loader=train_loader, validation_loader=valid_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        required=True,
    )

    parser.add_argument(
        "--fold_num",
        "-fn",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gpus",
        "-g",
        type=str,
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    main(args)