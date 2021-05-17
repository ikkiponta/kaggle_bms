import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from configure import *
from torch.nn.utils.rnn import pack_padded_sequence

from models.fairseq_transfomer import *
# from models.pre_transfomer import *

# https://towardsdatascience.com/how-to-code-the-transformer-in-pytorch-24db27c8f9ec
# https://github.com/RoyalSkye/Image-Caption

image_dim = 1024
text_dim  = 1024
decoder_dim = 1024
num_layer = 2
num_head = 8
ff_dim = 1024
num_pixel=10*10


class BeamSearchNode(object):
    def __init__(self, hiddenstate, previousNode, wordId, logProb, length):
        '''
        :param hiddenstate:
        :param previousNode:
        :param wordId:
        :param logProb:
        :param length:
        '''
        self.h = hiddenstate
        self.prevNode = previousNode
        self.wordid = wordId
        self.logp = logProb
        self.leng = length

    def eval(self, alpha=1.0):
        reward = 0
        # Add here a function for shaping a reward

        return self.logp / float(self.leng - 1 + 1e-6) + alpha * reward


 
# class SwishFunction(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, x):
#         ctx.save_for_backward(x)
#         y = x * torch.sigmoid(x)
#         return y

#     @staticmethod
#     def backward(ctx, grad_output):
#         x = ctx.saved_variables[0]
#         sigmoid = torch.sigmoid(x)
#         return grad_output * (sigmoid * (1 + x * (1 - sigmoid)))

# F_swish = SwishFunction.apply

# class Swish(nn.Module):
#     def forward(self, x):
#         return F_swish(x)

def beam_search_decoder(post, k):
    """Beam Search Decoder

    Parameters:

        post(Tensor) – the posterior of network.
        k(int) – beam size of decoder.

    Outputs:

        indices(Tensor) – a beam of index sequence.
        log_prob(Tensor) – a beam of log likelihood of sequence.

    Shape:

        post: (batch_size, seq_length, vocab_size).
        indices: (batch_size, beam_size, seq_length).
        log_prob: (batch_size, beam_size).

    Examples:

        >>> post = torch.softmax(torch.randn([32, 20, 1000]), -1)
        >>> indices, log_prob = beam_search_decoder(post, 3)

    """

    batch_size, seq_length, _ = post.shape
    log_post = post.log()
    log_prob, indices = log_post[:, 0, :].topk(k, sorted=True)
    indices = indices.unsqueeze(-1)
    for i in range(1, seq_length):
        log_prob = log_prob.unsqueeze(-1) + log_post[:, i, :].unsqueeze(1).repeat(1, k, 1)
        log_prob, index = log_prob.view(batch_size, -1).topk(k, sorted=True)
        indices = torch.cat([indices, index.unsqueeze(-1)], dim=-1)
    return indices, log_prob
    

def swish(x, inplace: bool = False):
    """Swish - Described originally as SiLU (https://arxiv.org/abs/1702.03118v3)
    and also as Swish (https://arxiv.org/abs/1710.05941).
    TODO Rename to SiLU with addition to PyTorch
    """
    return x.mul_(x.sigmoid()) if inplace else x.mul(x.sigmoid())


class Swish(nn.Module):
    def __init__(self, inplace: bool = False):
        super(Swish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return swish(x, self.inplace)


class Encoder(nn.Module):
    def __init__(self,net_type):
        super(Encoder, self).__init__()

        self.cnn = timm.create_model(net_type, pretrained=True)
        self.n_features = self.cnn.classifier.in_features


    def forward(self, x):
        bs = x.size(0)
        features = self.cnn.forward_features(x)
        return features

    def freeze_parameter(self):
        for param in self.cnn.parameters():
            param.requires_grad = False



class Net(nn.Module):

    def __init__(self,net_type):
        super(Net, self).__init__()
        self.cnn = Encoder(net_type)
        self.image_embed = nn.Sequential(
            nn.Conv2d(self.cnn.n_features,image_dim, kernel_size=1, bias=None),
            nn.BatchNorm2d(image_dim),
            Swish()
        )

        self.image_pos    = PositionEncode2D(image_dim,int(num_pixel**0.5)+1,int(num_pixel**0.5)+1) #nn.Identity() #
        self.image_encode = TransformerEncode(image_dim, ff_dim, num_head, num_layer)

        #---

        self.text_pos    = PositionEncode1D(text_dim,max_length)#nn.Identity() #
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

        # encoder_padding_mask = create_padding_mask(image, num_pixel)

        #---
        image_embed = self.cnn(image)
        image_embed = self.image_embed(image_embed)
        image_embed = self.image_pos(image_embed)
        image_embed = image_embed.permute(2,3,0,1).contiguous()
        image_embed = image_embed.reshape(num_pixel, batch_size, image_dim)
        image_embed = self.image_encode(image_embed)

        # print("image: ", image_embed.shape) # torch.Size([100, 7, 1024])

        text_embed = self.token_embed(token)
        text_embed = self.text_pos(text_embed).permute(1,0,2).contiguous()

        # print("text: ", text_embed.shape) # torch.Size([300, 7, 1024])


        text_mask = np.triu(np.ones((max_length, max_length)), k=1).astype(np.uint8)
        text_mask = torch.autograd.Variable(torch.from_numpy(text_mask)==1).to(device)

        #----
        # <todo> mask based on length of token?
        # <todo> perturb mask as augmentation https://arxiv.org/pdf/2004.13342.pdf

        x = self.text_decode(text_embed, image_embed, text_mask)
        x = x.permute(1,0,2).contiguous()

        # print("decode output", x.shape) # torch.Size([7, 300, 1024]) #(batch_size, max_length, decoder_dim)

        logit = self.logit(x) # (batch_size, max_length, vocab_size)
        return logit


    #---decoder ---
    @torch.jit.export
    def forward_beam_decode(self, image):
        image_dim = 1024
        text_dim  = 1024
        decoder_dim = 1024
        num_layer = 2
        num_head = 8
        ff_dim = 1024
        num_pixel=10*10
        STOI = {
            '<sos>': 190,
            '<eos>': 191,
            '<pad>': 192,
        }

        image_size = 320
        vocab_size = 193
        max_length = 300  #256 # 275

        #--------------------------------------------------
        device = image.device
        batch_size = len(image)

        n_best_list = []

        #---
        image_embed = self.cnn(image)
        image_embed = self.image_embed(image_embed)
        image_embed = self.image_pos(image_embed)
        image_embed = image_embed.permute(2,3,0,1).contiguous()
        image_embed = image_embed.reshape(num_pixel, batch_size, image_dim)
        image_embed = self.image_encode(image_embed)

        token = torch.full((batch_size, max_length), STOI['<pad>'],dtype=torch.long).to(device)
        text_pos = self.text_pos.pos
        token[:,0] = STOI['<sos>']


        #-------------------------------------
        eos = STOI['<eos>']
        pad = STOI['<pad>']

        # fast version
        # https://github.com/pytorch/fairseq/blob/21b8fb5cb1a773d0fdc09a28203fe328c4d2b94b/fairseq/sequence_generator.py#L245-L247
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


    @torch.jit.export
    def forward_argmax_decode(self, image):
        image_dim = 1024
        text_dim  = 1024
        decoder_dim = 1024
        num_layer = 2
        num_head = 8
        ff_dim = 1024
        num_pixel=10*10
        STOI = {
            '<sos>': 190,
            '<eos>': 191,
            '<pad>': 192,
        }

        image_size = 320
        vocab_size = 193
        max_length = 300  #256 # 275

        #--------------------------------------------------
        device = image.device
        batch_size = len(image)

        #---

        image_embed = self.cnn(image)
        image_embed = self.image_embed(image_embed)
        image_embed = self.image_pos(image_embed)
        image_embed = image_embed.permute(2,3,0,1).contiguous()
        image_embed = image_embed.reshape(num_pixel, batch_size, image_dim)
        image_embed = self.image_encode(image_embed)

        preds = torch.zeros((batch_size, max_length, vocab_size), dtype=torch.float, device=device) - 20
        token = torch.full((batch_size, max_length), STOI['<pad>'],dtype=torch.long).to(device)
        text_pos = self.text_pos.pos
        token[:,0] = STOI['<sos>']


        #-------------------------------------
        eos = STOI['<eos>']
        pad = STOI['<pad>']

        # fast version
        # https://github.com/pytorch/fairseq/blob/21b8fb5cb1a773d0fdc09a28203fe328c4d2b94b/fairseq/sequence_generator.py#L245-L247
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
                preds[:, t+1] = l
                k = torch.argmax(l, -1)  # predict max
                token[:, t+1] = k

                if ((k == eos) | (k == pad)).all():  break


        return preds[:, 1:]
        # if logits:
        #     return preds[:, 1:]
        # predict = token[:, 1:]
        return predict



# loss #################################################################
def seq_cross_entropy_loss(logit, token, length):
    truth = token[:, 1:]
    L = [l - 1 for l in length]
    logit = pack_padded_sequence(logit, L, batch_first=True).data
    truth = pack_padded_sequence(truth, L, batch_first=True).data
    loss = F.cross_entropy(logit, truth, ignore_index=STOI['<pad>'])
    return loss

# check #################################################################


def run_check_net():
    net_type = "efficientnet_v2s"
    batch_size = 7
    C,H,W = 3, 320, 320
    image = torch.randn((batch_size, C, H, W))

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
    net = Net(net_type)
    net.train()
    logit = net(image, token, length)

    print('vocab_size',vocab_size)
    print('max_length',max_length)
    print('')

    print(length)
    print(length.shape)
    print(token.shape)
    print(image.shape)
    print('---')

    print(logit.shape)
    print('---')

    net.eval()
    net = torch.jit.script(net)

    predict = net.forward_argmax_decode(image)
    print(predict.shape)
    print(predict)


# main #################################################################
if __name__ == '__main__':
    run_check_net()
    pass
