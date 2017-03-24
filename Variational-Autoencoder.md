## Introduction
Briefly speaking, Variational Autoencoder is the neural network that can **encode** the image into a vector in the latent space of **z** real numbers. The vector is supposed to be a random sample drawn from a z-dimensional normal distribution. Then from the encoded vector representation, the Decoder network can then **decode** the vector and obtain the original image back. The reason why the latent space is z-dimensional normal distribution is that we can then draw random samples from the distribution and fetch them into Decoder network. Then we can obtain brand new images that are not even in the dataset we trained on!!! 

If you haven't learned anything about VAE, [here](http://kvfrans.com/variational-autoencoders-explained/) is a good place to find explanation. The next sessions will assume the basic knowledge about VAE.

## Most Basic VAE network
The most basic VAE network links the images, each flattened from a image matrix into a single vector of length dim*dim. Then the input, of size [batch_size, dim*dim] is fed into 3 layers of fully connected layers. Then the last fully connected layers produce a mean and standard deviation vector in the latent space. 

### Mnist dataset 
Mnist dataset has images coded in 0 and 1, namely white and black. 
Let's try to run it with the basic network with **z = 100**. This is supposed to be a overkill because the image dimension is in 28*28 = 784, and we are merely compressing the data by a factor of 7. 

The network becomes stable after several epochs:
```
('Epoch:', '0000', 'cost=', '7667393.486328125')
('Epoch:', '0001', 'cost=', '4704399.156250000')
('Epoch:', '0002', 'cost=', '4212229.031250000')
('Epoch:', '0003', 'cost=', '4010008.686523438')
('Epoch:', '0004', 'cost=', '3880332.463867188')
('Epoch:', '0005', 'cost=', '3792471.577148438')
('Epoch:', '0006', 'cost=', '3725320.927734375')
('Epoch:', '0007', 'cost=', '3677255.272460938')
('Epoch:', '0008', 'cost=', '3638155.862304688')
('Epoch:', '0009', 'cost=', '3600829.377929688')
('Epoch:', '0010', 'cost=', '3575842.495117188')
('Epoch:', '0011', 'cost=', '3545074.799804688')
('Epoch:', '0012', 'cost=', '3524245.027832031')
```
Here is the result: 

Looks pretty good, doesn't it?
Now let's decrease the dimension of latent space:


