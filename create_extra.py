import numpy as np
import pandas as pd
import re
from tqdm.auto import tqdm
import glob
tqdm.pandas()
import os
import torch
from torch.utils.data import Dataset
import cv2

from albumentations import (
    Compose, OneOf, Normalize, Resize, HorizontalFlip, VerticalFlip, Rotate, RandomRotate90, CenterCrop
    )

from albumentations.pytorch import ToTensorV2

import rdkit.Chem as Chem
from rdkit.Chem import Draw

from matplotlib import pyplot as plt
import sys
from utils import YNakamaTokenizer, write_pickle_to_file, read_pickle_from_file
from joblib import Parallel, delayed, dump, load


data_dir = "./data"
class Tokenizer(object):
    
    def __init__(self, is_load="extra_tokenizer.stoi.pickle"):
        self.stoi = {}
        self.itos = {}

        if is_load is not None:
            self.stoi = read_pickle_from_file(os.path.join(data_dir, is_load))
            self.itos = {k: v for v, k in self.stoi.items()}

    def __len__(self):
        return len(self.stoi)
    
    def fit_on_texts(self, texts):
        vocab = set()
        for text in texts:
            vocab.update(text.split(' '))
        vocab = sorted(vocab)
        vocab.append('<sos>')
        vocab.append('<eos>')
        vocab.append('<pad>')
        for i, s in enumerate(vocab):
            self.stoi[s] = i
        self.itos = {item[1]: item[0] for item in self.stoi.items()}
        
    def text_to_sequence(self, text):
        sequence = []
        sequence.append(self.stoi['<sos>'])
        for s in text.split(' '):
            sequence.append(self.stoi[s])
        sequence.append(self.stoi['<eos>'])
        return sequence
    
    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            sequence = self.text_to_sequence(text)
            sequences.append(sequence)
        return sequences

    def sequence_to_text(self, sequence):
        return ''.join(list(map(lambda i: self.itos[i], sequence)))
    
    def sequences_to_texts(self, sequences):
        texts = []
        for sequence in sequences:
            text = self.sequence_to_text(sequence)
            texts.append(text)
        return texts
    
    def predict_caption(self, sequence):
        caption = ''
        for i in sequence:
            if i == self.stoi['<eos>'] or i == self.stoi['<pad>']:
                break
            caption += self.itos[i]
        return caption
    
    def predict_captions(self, sequences):
        captions = []
        for sequence in sequences:
            caption = self.predict_caption(sequence)
            captions.append(caption)
        return captions


def sp_noise(image):
    #https://gist.github.com/lucaswiman/1e877a164a69f78694f845eab45c381a
    output = image.copy()
    if len(image.shape) == 2:
        black = 0
        white = 255            
    else:
        colorspace = image.shape[2]
        if colorspace == 3:  # RGB
            black = np.array([0, 0, 0], dtype='uint8')
            white = np.array([255, 255, 255], dtype='uint8')
        else:  # RGBA
            black = np.array([0, 0, 0, 255], dtype='uint8')
            white = np.array([255, 255, 255, 255], dtype='uint8')
    probs = np.random.random(image.shape[:2])
    image[probs < .00015] = black
    image[probs > .85] = white
    return image


def noisy_inchi(inchi, inchi_path, add_noise=True, crop_and_pad=True):
    mol = Chem.MolFromInchi(inchi)
    d = Draw.rdMolDraw2D.MolDraw2DCairo(320, 320)
    # https://www.kaggle.com/stainsby/improved-synthetic-data-for-bms-competition-v3
    Chem.rdDepictor.SetPreferCoordGen(True)
    d.drawOptions().maxFontSize=14
    d.drawOptions().multipleBondOffset=np.random.uniform(0.05, 0.2)
    d.drawOptions().useBWAtomPalette()
    d.drawOptions().bondLineWidth=1
    d.drawOptions().additionalAtomLabelPadding=np.random.uniform(0, .2)
    d.DrawMolecule(mol)
    d.FinishDrawing()
    d.WriteDrawingText(inchi_path)  
    if crop_and_pad:
        img = cv2.imread(inchi_path, cv2.IMREAD_GRAYSCALE)
        crop_rows = img[~np.all(img==255, axis=1), :]
        img = crop_rows[:, ~np.all(crop_rows==255, axis=0)]
        img = cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.imread(inchi_path)
    if add_noise:
        img = sp_noise(img)

    ret = cv2.imwrite(inchi_path, img)
    assert ret, "output error"

    return img


# ====================================================
# Dataset
# ====================================================
OUTPUT_DIR = "./data/extra_320"
class ExternalDataset(Dataset):
    def __init__(self, df, tokenizer, transform=None):
        super().__init__()
        self.df = df
        self.tokenizer = tokenizer
        self.labels = df['sequence'].values
        self.inchis = df['InChI'].values
        self.image_id = df["image_id"].values
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        inchi = self.inchis[idx]
        image = noisy_inchi(inchi, inchi_path=f'{OUTPUT_DIR}/{self.image_id[idx]}')
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        label = self.labels[idx]
        # label = self.tokenizer.text_to_sequence(label)
        label_length = len(label)
        label_length = torch.LongTensor([label_length])
        # return image, torch.LongTensor(label), label_length



def create_image(image_id, inchi):
    image = noisy_inchi(inchi, inchi_path=f'{OUTPUT_DIR}{image_id}')
    print(f'{OUTPUT_DIR}/{image_id}.png')
    print(image.shape)



def get_transforms(*, data, size=224):
    return Compose([
        Resize(size, size),
        ToTensorV2(),
    ])

if __name__ == "__main__":
    extra = read_pickle_from_file("./data/df_extra_small_ver2.csv.pickle")
    tokenizer = Tokenizer()

    extra = extra.query("length >= 150 and length < 400")
    print(extra.shape)
   

    l = set([i.split("/")[-1] for i in glob.glob("/home/koga/workspace/kaggle_molecular_translation/data/extra_224/*")])

    extra = extra[~extra["image_id"].isin(l)]
    ext_dataset = ExternalDataset(extra, tokenizer, transform=get_transforms(data='valid')) 

    print("remainging: ", extra.shape[0])
    for i in range(0, extra.shape[0]):
        ext_dataset[i]
        if i%100 == 0: print(i)

    # Parallel(n_jobs=-1, verbose=8)([delayed(ext_dataset[i])() for i in range(extra.shape[0])])


