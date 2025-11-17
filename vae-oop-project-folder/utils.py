import tensorflow as tf
from mpl_toolkits.axes_grid1 import ImageGrid
import tensorflow as tf
import matplotlib.pyplot as plt

class Trainer:
    
    def __init__(self, vae, tr_data):
        self._vae = vae
        self._tr_data = tr_data
        self._optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
        
    def train(self, epochs, verbose):
        for epoch in range(1, int(epochs)+1):
            for batch in self._tr_data:
                loss = -self._vae.train(batch, self._optimizer)
            if verbose == 0:
                continue
            elif verbose == 1:
                print(f'epoch: {epoch}/{epochs}') 
            elif  verbose == 2:
                print(f'epoch: {epoch}/{epochs}, loss: {loss}')

def plot_grid(images, filename, N=10,C=10,figsize=(24., 28.),name='posterior'):

    fig = plt.figure(figsize=figsize)
    grid = ImageGrid(fig, 111,  # similar to subplot(111)
                    nrows_ncols=(N, C),  
                    axes_pad=0,  # pad between Axes in inch.
                    )
    for ax, im in zip(grid, images):
        # Iterating over the grid returns the Axes.
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig('./xhat_'+filename+'_'+name+'.pdf')
    plt.close()

def visualize_latent(data, labels, filename):
    
        plt.figure(figsize=(10, 8))
        plt.scatter(data[:, 0], data[:, 1], c=labels, label=f'{filename} test data', alpha=0.5)
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.title(f'Latent Space Visualization using TSNE {filename}')
        plt.savefig(f'./{filename}_latent_space_tsne.pdf', dpi = 300, bbox_inches='tight')
        plt.close()

        