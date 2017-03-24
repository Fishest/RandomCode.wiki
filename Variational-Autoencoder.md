## Introduction
Briefly speaking, Variational Autoencoder is the neural network that can **encode** the image into a vector in the latent space of **z** real numbers. The vector is supposed to be a random sample drawn from a z-dimensional normal distribution. Then from the encoded vector representation, the Decoder network can then **decode** the vector and obtain the original image back. The reason why the latent space is z-dimensional normal distribution is that we can then draw random samples from the distribution and fetch them into Decoder network. Then we can obtain brand new images that are not even in the dataset we trained on!!! 

If you haven't learned anything about VAE, [here](http://kvfrans.com/variational-autoencoders-explained/) is a good place to find explanation. The next sessions will assume the basic knowledge about VAE.

## Most Basic VAE network
The most basic VAE network links the images, each flattened from a image matrix into a single vector of length dim*dim. Then the input, of size [batch_size, dim*dim] is fed into 3 layers of fully connected layers. Then the last fully connected layers produce a mean and standard deviation vector in the latent space. 

### Mnist dataset with 0,1 value in images
Let's Start on Mnist dataset first.


