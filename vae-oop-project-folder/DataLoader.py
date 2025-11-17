import numpy as np
import subprocess
import pickle
import tensorflow as tf
import os

urls = {'mnist_color': {'test': 'https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=0', 
        'train': 'https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=0',
        'labels': 'https://www.dropbox.com/scl/fi/fkf20sjci5ojhuftc0ro0/mnist_color_y_te.npy?rlkey=fshs83hd5pvo81ag3z209tf6v&st=99z1o18q&dl=0'},
        'mnist_bw': {'test': 'https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=0',
        'train': 'https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=0',
        'labels': 'https://www.dropbox.com/scl/fi/8kmcsy9otcxg8dbi5cqd4/mnist_bw_y_te.npy?rlkey=atou1x07fnna5sgu6vrrgt9j1&st=m05mfkwb&dl=0'}}

class DataLoader:
    
    def __init__(self, filename):
        
        self.filename = filename
        self._dset_train = None
        self._dset_test = None
        self._labels = None
    
    def download_data(self):
        
        for key in ['train', 'test', 'labels']:
            
            url = urls[self.filename][key]
            output = url.split('/')[-1].split('?')[0]
            if not os.path.exists(output):
                subprocess.run(["wget", url, "-O", output])
    
    def load_data(self):
        
        self._labels = np.load(f"{self.filename}_y_te.npy")
    
    def preprocess_data(self):
        raise NotImplementedError 
    
    def apply_tf(func):
        @property 
        def wrapper(self):
            data = func(self)
            return tf.data.Dataset.from_tensor_slices(data)
        return wrapper
    
     
    @apply_tf    
    def get_training_data(self):
        return self._dset_train
    
    @apply_tf 
    def get_test_data(self):
        return self._dset_test

    @apply_tf 
    def get_labels(self):
        return self._labels

class BWLoader(DataLoader):
    
    def __init__(self):
        
        super().__init__('mnist_bw')
    
    def load_data(self):
        
        super().load_data()
        self._dset_train = np.load(f"{self.filename}.npy")
        self._dset_test = np.load(f"{self.filename}_te.npy")
        
    
    def preprocess_data(self):
        
        self._dset_train = (self._dset_train/255).reshape(len(self._dset_train),784)
        self._dset_test = (self._dset_test/255).reshape(len(self._dset_test), 784)
    
class ColorLoader(DataLoader):
    
    def __init__(self, version):
        
        super().__init__('mnist_color')
        self.version = version
        
    def load_data(self):
        
        super().load_data()
        with open(f'{self.filename}.pkl', 'rb') as f:
                self._dset_train = pickle.load(f)[self.version]
        with open(f'{self.filename}_te.pkl', 'rb') as f:
                self._dset_test = pickle.load(f)[self.version]
                    
    def preprocess_data(self):
        return