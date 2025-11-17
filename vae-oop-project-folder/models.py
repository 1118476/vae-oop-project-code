import tensorflow as tf
from tensorflow.keras import layers, Sequential
import numpy as np

def encoder_mlp(input_shape = (28*28,), units = 400, activation  = 'relu', latent_dim = 20):
    model = Sequential(
                        [ 
                        layers.InputLayer(input_shape=input_shape),
                        layers.Dense(units,activation=activation),
                        layers.Dense(2*latent_dim),
                        ]
                        )
    return model

def decoder_mlp(units = 400, activation  = 'relu', latent_dim = 20, output_dim  = 28*28):
    model = Sequential(
                        [
                        layers.InputLayer(input_shape=latent_dim),
                        layers.Dense(units,activation=activation),
                        layers.Dense(output_dim),
                        ]
                        )
    return model

def encoder_conv(input_shape = (28,28,3), filters = 32, kernel_size = 3, strides = 2, activation  = 'relu', latent_dim = 50):
    
    model = Sequential(
                        [
                        layers.InputLayer(input_shape=input_shape),
                        layers.Conv2D(
                          filters=filters,   kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Conv2D(
                          filters=2*filters, kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Conv2D(
                          filters=4*filters, kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Flatten(),
                        layers.Dense(2*latent_dim)
                        ]
                        )
    return model

def decoder_conv(target_shape=(4,4,128), channel_out=3, units = np.prod((4,4,128)), filters = 32, kernel_size = 3, activation  = 'relu', latent_dim = 50, strides = 2):
    
    model = Sequential(
                        [
                        layers.InputLayer(input_shape=(latent_dim,)),
                        layers.Dense(units=units, activation=activation),
                        layers.Reshape(target_shape=target_shape),
                        layers.Conv2DTranspose(
                            filters=filters*2, kernel_size=kernel_size, strides=strides, padding='same',output_padding=0,
                            activation=activation),
                        layers.Conv2DTranspose(
                            filters=filters, kernel_size=kernel_size, strides=strides, padding='same',output_padding=1,
                            activation=activation),
                        layers.Conv2DTranspose(
                            filters=channel_out, kernel_size=kernel_size, strides=strides, padding='same', output_padding=1),
                        layers.Activation('linear', dtype='float32'),
                        ]
                        )
    return model