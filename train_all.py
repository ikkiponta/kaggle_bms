import argparse
import importlib
import os
import torch
import random
import numpy as np
import pandas as pd
from datasets.dataset import make_fold, BmsDataset, null_collate, FixNumSampler
from torch.utils.data import WeightedRandomSampler
from utils import load_tokenizer
from trainer import PytorchTrainer
from models.tnt_transfomer import Net as NetA
from models.cnn_transfomer import Net as NetB
from models.multiencoder_transfomer import Net as NetC
from utils import read_pickle_from_file, write_pickle_to_file
import glob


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

    train_df = read_pickle_from_file("./data/"+'/df_train_small_ver2.csv.pickle')
    train_df = train_df.rename({"InChI_1": "formula"}, axis=1)
    train_df.loc[:, "path"] = "train"
    train_df.loc[:, 'orientation'] = 0
    train_df.loc[:, "fold"] = -1

    extra = read_pickle_from_file("./data/df_extra_small_ver2.csv.pickle")
    extra_images = set([i.split("/")[-1] for i in glob.glob("./data/extra_224/*")])
    extra = extra[extra["image_id"].isin(extra_images)].reset_index()

    # extra = extra.query("150 <= length and length < 400").reset_index()
    extra = extra.rename({"InChI_1": "formula"}, axis=1)
    train_df = train_df.rename({"InChI_1": "formula"}, axis=1)

    extra.loc[:,'path']=f'extra_224'
    extra.loc[:, "orientation"] = 0
    extra.loc[:, "fold"] = -1

    cols = ['image_id', 'InChI', 'formula', 'text', 'sequence', 'length', 'fold',
       'path', 'orientation']
    train_df = pd.concat([train_df[cols], extra[cols]]).reset_index()

    df = pd.DataFrame()
    df_l = []
    max_num = 10000
    for l, v in train_df["length"].value_counts().iteritems():
        if v >= max_num:
            new_sample = train_df[train_df["length"] == l].sample(max_num)
        else:
            new_sample = train_df[train_df["length"] == l]

        df_l.append(new_sample)

    df = pd.concat(df_l)
    train_df = df.reset_index()




    print(train_df.head())


    tokenizer = load_tokenizer(is_load=config.tokenizer_path)
    train_dataset = BmsDataset(train_df,tokenizer, config.train_transforms)

    train_df["weight_len"] = train_df["length"]/max(train_df["length"]) 
    # Weight for layers
    layers = train_df["InChI"].str.findall("/(.)").astype(str)
    layers_count = layers.map(layers.value_counts().to_dict())
    train_df["weight_layers"] = 1 - layers_count/len(layers_count)
    # Combined weights
    train_df["weights"] = train_df["weight_len"]*train_df["weight_layers"]
    train_sampler = WeightedRandomSampler(train_df["weights"], num_samples=len(train_dataset),
                                            replacement=True)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler = train_sampler,
        batch_size=config.batch_size,
        drop_last=True,
        num_workers=8,
        pin_memory=True,
        collate_fn=null_collate,
    )
    

    net = AmpNet(**config.model_params).cuda()
    runner = PytorchTrainer(model=net, device=device, config=config, tokenizer=tokenizer)

    if  config.is_load is not None:
        runner.load(config.is_load, jit=False, only_model=True)
    
    runner.fit(train_loader=train_loader, validation_loader=None)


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