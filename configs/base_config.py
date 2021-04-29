
class BaseConfig():
    def __init__(self):
        self.STOI = {
            '<sos>': 190,
            '<eos>': 191,
            '<pad>': 192,
        }

        self.image_size = 224
        self.vocab_size = 193
        self.max_length = 300 #275

    def update(self, key, value):
        pass