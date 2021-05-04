if 0:
    STOI = {
        '<sos>': 190,
        '<eos>': 191,
        '<pad>': 192,
    }


    image_size = 224
    vocab_size = 193
    max_length = 300 #275

else:
    STOI = {
        '<sos>': 36,
        '<eos>': 37,
        '<pad>': 38,
    }


    image_size_ = 384
    vocab_size = 39
    max_length = 400 #391