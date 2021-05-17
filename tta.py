import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np


def do_tta(model, x, eos_token, **kwargs):
    # print(kwargs)
    preds1 = F.softmax(model.forward_argmax_decode(x, **kwargs), -1).cpu().numpy()
    # return preds1.argmax(-1), np.zeros((preds1.shape[0],))
    preds2 = F.softmax(model.forward_argmax_decode(x.flip(2), **kwargs), -1).cpu().numpy()
    # for me center crop works better.
    # x = TF.resize(TF.center_crop(x, (128, 224)), (320, 320))
    # preds3 = F.softmax(model.forward_argmax_decode(x, **kwargs), -1).cpu().numpy()
    preds3 = F.softmax(model.forward_argmax_decode(x.flip(3), **kwargs), -1).cpu().numpy()

    prob1, prob2 = np.zeros(preds1.shape[0],), np.zeros(
        preds2.shape[0],
    )
    prob3 = np.zeros(
        preds1.shape[0],
    )
    best_idx1, best_idx2 = (
        preds1.argmax(-1),
        preds2.argmax(-1),
    )
    best_idx3 = preds3.argmax(-1)
    pred_lengths1 = (best_idx1 == eos_token).argmax(1)
    pred_lengths2 = (best_idx2 == eos_token).argmax(1)
    pred_lengths3 = (best_idx3 == eos_token).argmax(1)

    max_lengths = np.maximum(pred_lengths1, pred_lengths2, pred_lengths3)
    for b, l in zip(range(preds1.shape[0]), max_lengths):
        # prob1[b] = np.min(preds1[b, :pred_lengths1[b], best_idx1[b]])
        # prob2[b] = np.min(preds1[b, :pred_lengths2[b], best_idx2[b]])
        # prob3[b] = np.min(preds1[b, :pred_lengths3[b], best_idx3[b]])
        for seq in range(l):
            if seq < pred_lengths1[b]:
                # prob1[b] = np.minimum(preds1[b, seq, best_idx1[b, seq]], prob1[b])
                prob1[b] += preds1[b, seq, best_idx1[b, seq]]
            if seq < pred_lengths2[b]:
                # prob2[b] = np.minimum(preds2[b, seq, best_idx2[b, seq]], prob2[b])
                prob2[b] += preds2[b, seq, best_idx2[b, seq]]
            if seq < pred_lengths3[b]:
                # prob3[b] = np.minimum(preds3[b, seq, best_idx3[b, seq]], prob3[b])
                prob3[b] += preds3[b, seq, best_idx3[b, seq]]

    prob1 = prob1 / pred_lengths1
    prob2 = prob2 / pred_lengths2
    prob3 = prob3 / pred_lengths3
    preds = np.where((prob1 > prob2)[:, None], best_idx1, best_idx2)
    preds = np.where((prob3 > prob1)[:, None], best_idx3, preds)
    prob = np.maximum(prob1, prob2, prob3)
    return preds, prob
