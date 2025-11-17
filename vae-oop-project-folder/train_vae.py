import os
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
os.environ["XLA_FLAGS"] = "--xla_cpu_enable_x2apic=false"
from create import LoaderCreate, VAECreate
from utils import Trainer, plot_grid, visualize_latent
import argparse
import textwrap

def main():
    
    parser = argparse.ArgumentParser(prog='Variational Autoencoder', 
                                     description = textwrap.dedent('''
                                                                   Program makes VAE on the two types of MNIST datasets.
                                                                   It includes training a model itself, plotting new generated images from prior/posterior distribution and visualizing latent space using TSNE.
                                                                   Program is executed from comand line. Dataset type, version of the color dataset, number of epochs and types of generating and plotting can be chosen.
                                                                   '''),
                                     epilog=textwrap.dedent('''
                                                            Examples:
                                                            python train_vae.py --dset mnist_color --epochs 50 --version m1 --visualize_latent
                                                            python train_vae.py --dset mnist_bw --epochs 50 --generate_from_prior
                                                            python train_vae.py --dset mnist_color --epochs 20 --generate_from_posterior
                                                            '''))
    parser.add_argument('--dset', type = str, required = True, choices =['mnist_bw' , 'mnist_color'], 
                        help='Type of mnist dataset used for training. Options: ["mnist_bw", "mnist_color"]')
    parser.add_argument('--epochs', type = int, default=20, help='Number of epochs to train the model')
    parser.add_argument('--version', default = 'm1', required = False, choices= ["m0", "m1", "m2", "m3", "m4"],
                        help='Version of the used images in mnist_color. Options: ["m0", "m1", "m2", "m3", "m4"]')
    parser.add_argument('--visualize_latent', action='store_true',
                        help='Method to generate and save pictures representing latent space of z')
    parser.add_argument('--generate_from_prior', action='store_true', 
                        help='Method to generate and save pictures showing images with prior distribution used for decoding')
    parser.add_argument('--generate_from_posterior', action='store_true', 
                        help='Method to generate and save pictures showing images with posterior distribution used for decoding')
    parser.add_argument('--verbose', default = 1, type = int, required = False, choices= [0, 1, 2],
                        help='Option for printing of the training process. Options: [0, 1, 2]. Default = 1 (printing only epochs). If 0: printd nothing. If 2: prints epoch and loss')
    
    args = parser.parse_args()
    
    assert args.epochs>0, "Number of epochs should be positive."
    
    try:
        loader = LoaderCreate(args.dset, args.version).create_loader()
        loader.download_data()
        loader.load_data()
        loader.preprocess_data()
    except KeyError: 
        print('Wrong name of the dataset. Choose "mnist_bw" or "mnist_color"')
        return
    except FileNotFoundError:
        print('Data files not found after the download')
        return
    except Exception as e:
        print('Unexpected error in loading:', e)
        return

    tr_data = loader.get_training_data.batch(100)
    test_data = loader.get_test_data
    labels = loader.get_labels
    
    try:
        vae = VAECreate(args.dset).create_vae()
    except Exception as e:
        print('Unexpected error while creating vae:', e)
        return

    print('Training VAE:')
    
    try: 
        trainer = Trainer(vae, tr_data)
        trainer.train(args.epochs, args.verbose)
    except Exception as e:
        print('Unexpected error while training vae:', e)
        return
    
    if args.visualize_latent:
        try:
            data,labels = vae.get_latent_space(test_data, labels)
            visualize_latent(data, labels, args.dset)
        except ValueError:
            print('TSNE fails:', e)
            return
        except Exception as e:
            print('Unexpected error while making latent space with TSNE:', e)
            return
            

    if args.generate_from_prior:
        plot_grid(vae.generate_from_prior(args.dset), args.dset, name = 'prior')

    if args.generate_from_posterior:
        plot_grid(vae.generate_from_posterior(test_data, args.dset), args.dset, name = 'posterior')

if __name__ == "__main__":
    main()