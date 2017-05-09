## Introduction
[GAN](https://github.com/Fishest/RandomCode/wiki/Generative-Adversarial-Network) and [VAE](https://github.com/Fishest/RandomCode/wiki/Variational-Autoencoder) 
Combination of GAN and VAE can normalize the latent space to resemble normal distribution while the generator can consistently images that are reasonably real. The benefit is that vector operations can be used on the latent space to produce images with desired properties and features.
Results for GAN:
<p align="center">
  [[https://github.com/Fishest/RandomCode/blob/master/ML/ResearchModel/torch-gan/lfw_faces_gan_skip.gif]]
</p>


Results for reconstruction:
<p align="center">
  [[https://github.com/Fishest/RandomCode/blob/master/ML/ResearchModel/torch-gan/lfw_faces_reconstruction.gif]]
</p>

We can see that similar to the case of VAE, the reconstruction can converge quite quickly. Also the generator can produce reasonable images on randomly drawn examples from normal distribution.

The model still needs testing on non-generic images that do not have one single class. For instance, CIFAR and ImageNet datasets.