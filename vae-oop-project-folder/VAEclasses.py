import os
import tensorflow as tf
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from losses import kl_divergence, log_diag_mvn
from tensorflow.keras import layers
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


class BiCoder(layers.Layer):
    
    def __init__(self):
        super().__init__()
        
    def call(self):
        raise NotImplementedError
    
    def sample(self, mu, std):
        
        eps = tf.random.normal(mu.shape)
        x = mu + eps*std
        
        return x
    
class Encoder(BiCoder):

    def __init__(self, encoder, latent_dim):
        super().__init__()
        self._encoder = encoder
        self._latent_dim = latent_dim
        
    def call(self, x):
        
        out = self._encoder(x)
        mu  = out[:,:self._latent_dim]
        log_var = out[:,self._latent_dim:]
        std = tf.math.exp(0.5*log_var)
        return mu, std, log_var
    
    @property
    def latent_dim(self):
        return self._latent_dim

    
class Decoder(BiCoder):
    
    def __init__(self, decoder):
        super().__init__()
        self._decoder = decoder

    def call(self, z):
        
        mu = self._decoder(z)
        std = 0.75
        return mu, std
                  
class VAE(tf.keras.Model):
    
    def __init__(self, encoder, decoder):
        super().__init__()
        self._encoder = encoder
        self._decoder = decoder
        self._vae_loss = None 
        

    def call(self, x):
        
        mu_enc, std_enc, log_var = self._encoder(x)
        z = self._encoder.sample(mu_enc, std_enc)
        mu_dec, std_dec = self._decoder(z)
        x_hat = self._decoder.sample(mu_dec, std_dec)
        
        return x_hat, mu_enc, std_enc, log_var, mu_dec, std_dec
    
    def _compute_elbo(self, x):
        
            _, mu_enc, _, log_var, mu_dec, std_dec = self.call(x)
            elbo =  log_diag_mvn(x, mu_dec, tf.math.log(std_dec)) - kl_divergence(mu_enc, log_var)
            
            return tf.reduce_mean(elbo) 
        
    @tf.function
    def train(self, x, optimizer):
        with tf.GradientTape() as tape:
            elbo = self._compute_elbo(x)
            self._vae_loss = -elbo
 
        gradients = tape.gradient(self._vae_loss, self.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        return elbo
    
    def generate_from_prior(self, filename, n=10000):
    
        z = tf.random.normal((n, self._encoder.latent_dim))
        mu, _ = self._decoder(z)
        if filename == 'mnist_color':
            c = 3
        elif filename == 'mnist_bw':
            c = 1
        mu = mu.numpy().reshape(-1, 28, 28, c)

        return mu

    def generate_from_posterior(self, data, filename):
        
        test_batch = next(iter(data.batch(len(data))))
        x_hat, _, _, _, mu, _ = self.call(test_batch)

        if filename == 'mnist_color':
            c = 3
        elif filename == 'mnist_bw':
            c = 1
        mu = mu.numpy().reshape(-1, 28, 28, c)
        return mu

    def get_latent_space(self, data, labels):
        
        test_batch = next(iter(data.batch(len(data))))
        mu, std, _ = self._encoder(test_batch)
        z = self._encoder.sample(mu, std)
        z = z.numpy()
        tsne = TSNE(random_state=42)
        latent_space_z = tsne.fit_transform(z)
        labels = next(iter(labels.batch(len(labels))))
        labels = labels.numpy()
        return latent_space_z, labels

        
