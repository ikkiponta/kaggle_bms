from numpy.core.numerictypes import maximum_sctype
from models.fairseq_transfomer import TransformerDecode
import torch
import torch.nn as nn
import numpy as np
from models.tnt import tnt_s_patch16_224, tnt_s_patch16_384
from configure import *
from models.tnt import *
from torch.nn.utils.rnn import pack_padded_sequence
from typing import Dict, Optional
from torch import Tensor
from models.fairseq_transfomer import *


image_dim   = 512
text_dim    = 512
decoder_dim = 512
num_layer = 3
num_head  = 8
ff_dim = 1024

# https://towardsdatascience.com/how-to-code-the-transformer-in-pytorch-24db27c8f9ec
# https://github.com/RoyalSkye/Image-Caption

class Encoder(nn.Module):
    def __init__(self, net_type):
        super(Encoder, self).__init__()
        e = tnt_s_patch16_384(pretrained =True)
        self.e = e

    def forward(self, image):
        batch_size, C, H, W = image.shape
        x = 2 * image - 1  # ; print('input ',   x.size())


        pixel_embed = self.e.pixel_embed(x, self.e.pixel_pos)

        patch_embed = self.e.norm2_proj(self.e.proj(self.e.norm1_proj(pixel_embed.reshape(batch_size, self.e.num_patches, -1))))
        patch_embed = torch.cat((self.e.cls_token.expand(batch_size, -1, -1), patch_embed), dim=1)
        patch_embed = patch_embed + self.e.patch_pos
        patch_embed = self.e.pos_drop(patch_embed)

        for blk in self.e.blocks:
            pixel_embed, patch_embed = blk(pixel_embed, patch_embed)

        patch_embed = self.e.norm(patch_embed) #torch.Size([7, 197, 384])


        x = patch_embed
        return x



class Net(nn.Module):

    def __init__(self, net_type):
        super(Net, self).__init__()
        self.cnn = Encoder(net_type)
        self.image_encode = nn.Identity()

        #---
        self.text_pos    = PositionEncode1D(text_dim,max_length)
        self.token_embed = nn.Embedding(vocab_size, text_dim)
        self.text_decode = TransformerDecode(decoder_dim, ff_dim, num_head, num_layer)

        #---
        self.logit  = nn.Linear(decoder_dim, vocab_size)
        self.dropout = nn.Dropout(p=0.5)

        #----
        # initialization
        self.token_embed.weight.data.uniform_(-0.05, 0.05)
        self.logit.bias.data.fill_(0)
        self.logit.weight.data.uniform_(-0.05, 0.05)


    @torch.jit.unused
    def forward(self, image, token, length):
        device = image.device
        batch_size = len(image)
        #---

        image_embed = self.cnn(image)
        image_embed = self.image_encode(image_embed).permute(1,0,2).contiguous()

        text_embed = self.token_embed(token)
        text_embed = self.text_pos(text_embed).permute(1,0,2).contiguous()

        text_mask = np.triu(np.ones((max_length, max_length)), k=1).astype(np.uint8)
        text_mask = torch.autograd.Variable(torch.from_numpy(text_mask)==1).to(device)

        #----
        # <todo> mask based on length of token?
        # <todo> perturb mask as aug

        x = self.text_decode(text_embed, image_embed, text_mask)
        x = x.permute(1,0,2).contiguous()

        logit = self.logit(x)
        return logit


    @torch.jit.export
    def forward_argmax_decode(self, image):

        image_dim   = 512
        text_dim    = 512
        decoder_dim = 512
        num_layer = 3
        num_head  = 8
        ff_dim = 1024

        STOI = {
            '<sos>': 36,
            '<eos>': 37,
            '<pad>': 38,
        }
        vocab_size = 39
        image_size = image_size_
        
        max_length = 400  #256 # 275


        #---------------------------------
        device = image.device
        batch_size = len(image)

        image_embed = self.cnn(image)
        image_embed = self.image_encode(image_embed).permute(1,0,2).contiguous()

        token = torch.full((batch_size, max_length), STOI['<pad>'],dtype=torch.long, device=device)
        text_pos = self.text_pos.pos
        token[:,0] = STOI['<sos>']


        #-------------------------------------
        eos = STOI['<eos>']
        pad = STOI['<pad>']
        # https://github.com/alexmt-scale/causal-transformer-decoder/blob/master/tests/test_consistency.py
        # slow version
        # if 0:
        #     for t in range(max_length-1):
        #         last_token = token [:,:(t+1)]
        #         text_embed = self.token_embed(last_token)
        #         text_embed = self.text_pos(text_embed).permute(1,0,2).contiguous() #text_embed + text_pos[:,:(t+1)] #
        #
        #         text_mask = np.triu(np.ones((t+1, t+1)), k=1).astype(np.uint8)
        #         text_mask = torch.autograd.Variable(torch.from_numpy(text_mask)==1).to(device)
        #
        #         x = self.text_decode(text_embed, image_embed, text_mask)
        #         x = x.permute(1,0,2).contiguous()
        #
        #         l = self.logit(x[:,-1])
        #         k = torch.argmax(l, -1)  # predict max
        #         token[:, t+1] = k
        #         if ((k == eos) | (k == pad)).all():  break

        # fast version
        if 1:
            #incremental_state = {}
            incremental_state = torch.jit.annotate(
                Dict[str, Dict[str, Optional[Tensor]]],
                torch.jit.annotate(Dict[str, Dict[str, Optional[Tensor]]], {}),
            )
            for t in range(max_length-1):
                #last_token = token [:,:(t+1)]
                #text_embed = self.token_embed(last_token)
                #text_embed = self.text_pos(text_embed) #text_embed + text_pos[:,:(t+1)] #

                last_token = token[:, t]
                text_embed = self.token_embed(last_token)
                text_embed = text_embed + text_pos[:,t] #
                text_embed = text_embed.reshape(1,batch_size,text_dim)

                x = self.text_decode.forward_one(text_embed, image_embed, incremental_state)
                x = x.reshape(batch_size,decoder_dim)
                #print(incremental_state.keys())

                l = self.logit(x)
                k = torch.argmax(l, -1)  # predict max
                token[:, t+1] = k
                if ((k == eos) | (k == pad)).all():  break

        predict = token[:, 1:]
        return predict

    
# check #################################################################


def run_check_net():
    from losses.loss_factory import seq_anti_focal_cross_entropy_loss

    batch_size = 7
    C,H,W = 3, 224, 224
    image = torch.randn((batch_size,C,H,W))

    token  = np.full((batch_size, max_length), STOI['<pad>'], np.int64) #token
    length = np.random.randint(5,max_length-2, batch_size)
    length = np.sort(length)[::-1].copy()
    for b in range(batch_size):
        l = length[b]
        t = np.random.choice(vocab_size,l)
        t = np.insert(t,0,     STOI['<sos>'])
        t = np.insert(t,len(t),STOI['<eos>'])
        L = len(t)
        token[b,:L]=t

    token  = torch.from_numpy(token).long()



    #---
    net = Net()
    net.train()

    logit = net(image, token, length)
    loss = seq_anti_focal_cross_entropy_loss(logit, token, length)

    print(net.cnn(image).permute(1,0,2).contiguous().shape)
    print('vocab_size',vocab_size)
    print('max_length',max_length)
    print('')
    print(length)
    print(length.shape)
    print(token.shape)
    print(image.shape)
    print('---')

    print(logit.shape)
    print(loss)
    print('---')


    #---
    print('torch.jit.script(net)')
    net.eval()
    net = torch.jit.script(net)

    predict = net.forward_argmax_decode(image)
    print(predict.shape)


# main #################################################################
if __name__ == '__main__':
     run_check_net()