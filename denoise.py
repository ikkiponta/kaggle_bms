import os
import time
import urllib
from io import BytesIO
from json import load
from math import ceil, trunc
from pathlib import Path
from random import choice

import cv2
import IPython.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL.Image
import torch
import torch.nn as nn
from joblib import Parallel, delayed, dump, load
from PIL import Image
from sklearn import preprocessing
from tqdm import tqdm
import pathlib

# https://www.kaggle.com/c/bms-molecular-translation/discussion/223423
def convert_to_path(split: str):
    def aux(image_id: str) -> str:
        return "./data/{}/{}/{}/{}/{}.png".format(
            split, image_id[0], image_id[1], image_id[2], image_id 
        )

    return aux


class IMG_LOADER:
    
    def __init__(self, size=560, denoise=False):
        
        self.size = size
        self.denoise = denoise
    
        self.conv = nn.Conv2d(1, 1, (3, 3), padding=1, bias=False)
        self.conv.weight = torch.nn.Parameter(torch.ones(3, 3)[None, None, :, :])
        self.conv.require_grad = False
        
        
    def __call__(self, path):
        
        center = self.size // 2
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        #invert
        img = 255 - img 
        
        #denoise
        if self.denoise:
            denoised = img.reshape(-1).copy()
            denoised[(self.conv(torch.Tensor(img[None, None, :, :])).detach().numpy() <= 255).squeeze().reshape(-1)] = 0
            img = denoised.reshape(img.shape)
            
        
        #smart crop
        img = img[0<img.sum(axis=1), :]
        img = img[:, 0<img.sum(axis=0)]
        
        #get size
        h, w = img.shape
        
        #longer edge
        scale = self.size / max(h, w)
        
        #resize
        img = cv2.resize(img, (trunc(scale * w), trunc(scale * h)))
        
        #padding
        h, w = img.shape
        center_x, center_y = ceil(w / 2), ceil(h / 2)
                         
        _out = np.zeros((self.size, self.size), dtype=np.uint8)
        y = center-center_y
        x = center-center_x
        _out[y:y+h, x:x+w] = img
                              
        return _out

def save_img(img_path, size=320, is_train=True):
    img = cv2.imread(img_path)
    clean = np.zeros(img.shape, dtype=np.uint8)
    cv2.fastNlMeansDenoising(img, clean, h=24)
    clean2 = cv2.resize(clean,(size, size))

    save_path = img_path.split("/")
    
    if is_train:
        save_path[3] = f"train_{size}"
    else:
        save_path[2] = f"test_{size}"

    os.makedirs("/".join(save_path[:-1]), exist_ok=True)
    save_path = "/".join(save_path) 

    # img_path = pathlib.Path(img_path)
    # save_path = pathlib.Path(save_path)
    # print(img_path)
    # print(save_path)

    ret = cv2.imwrite(save_path, clean2)
    assert ret, "output error"


if __name__ == "__main__":
    size = 320
    is_train = False
    if is_train:
        train = pd.read_csv('./data/train_labels.csv')
        image_paths = train.image_id.apply(convert_to_path('train'))
        os.makedirs(f"./data/train_{size}", exist_ok=True)
    else:
        test = pd.read_csv('./data/sample_submission.csv')
        image_paths = test.image_id.apply(convert_to_path('test'))
        os.makedirs(f"./data/test_{size}", exist_ok=True)

    processed = Parallel(n_jobs=-1, verbose=3)([delayed(save_img)(image_paths[i], size, is_train) for i in range(16500, len(image_paths))])
    # i = 0
    # for x in image_paths:
    #     save_img(x, size, is_train)
    #     if i % 100 == 0: print(i)
    #     i+=1
    #     # break
