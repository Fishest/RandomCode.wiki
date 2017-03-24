## Introduction
In the field of image generation, we already covered [Variational Autoencoder](https://github.com/Fishest/RandomCode/wiki/Variational-Autoencoder). The problem of VAE is that the output image can be very blurry due to the pixel-by-pixel loss function. The network will easy converge to a solution that will blur the details to minimize the loss. To deal with this problem, Generative Adversarial Network uses a Discriminator that can determine whether an image is "real" or not and a Generator similar to that of VAE that can produce image. The idea is that two network competes with each other to produce **real** images. 

A much more detailed explanation can also be found [here](http://kvfrans.com/generative-adversial-networks-explained/)

Following sessions discuss whether this method works and how well it works in certain cases. We will skip the easy Mnist examples.

The code can be found [here](https://github.com/Fishest/RandomCode/tree/master/ML/Tensorflow/GAN)

## Cifar dataset
The most interesting thing in training the Cifar dataset is that the network no longer works if the image is normalized. 


## CelebA dataset
