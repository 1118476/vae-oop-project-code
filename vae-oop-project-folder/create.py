from DataLoader import BWLoader, ColorLoader
from VAEclasses import Encoder, Decoder, VAE
from models import encoder_conv, encoder_mlp, decoder_conv, decoder_mlp

class LoaderCreate:
    
    def __init__(self, filename, version):
        
        self._filename = filename
        self.version = version
    def create_loader(self):
    
        if self._filename == "mnist_bw":
            return BWLoader()
        elif self._filename == "mnist_color":
            return ColorLoader(self.version)

class VAECreate:
    
    def __init__(self, filename):
        
        self._filename = filename

    def create_vae(self):
    
        if self._filename == 'mnist_color':
            encoder = Encoder(encoder_conv(), 50)
            decoder = Decoder(decoder_conv())
        elif self._filename == 'mnist_bw':
            encoder = Encoder(encoder_mlp(), 20)
            decoder = Decoder(decoder_mlp())
        
        return VAE(encoder, decoder)


