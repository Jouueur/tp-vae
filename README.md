# Autoencodeur variationnel (VAE) – Fashion MNIST

TP 1.2 du cours *Introduction to Deep Generative Models* : un VAE convolutif en **PyTorch**, avec un espace latent en **2 dimensions**, entraîné sur Fashion MNIST pour reconstruire et générer des images de vêtements.

📓 Notebook : [`Brosset_TP_1_2_VAE.ipynb`](Brosset_TP_1_2_VAE.ipynb)

## Modèle

- **Encodeur** : 3 convolutions (1→32→64→128 canaux, stride 2), puis deux têtes linéaires qui prédisent **μ** et **log σ²**
- **Reparamétrisation** : `z = μ + σ·ε`, avec ε ~ N(0, 1), pour que le gradient traverse l'échantillonnage
- **Décodeur** : couche linéaire, puis 3 convolutions transposées (128→64→32→1), sortie sigmoïde
- **Perte (β-VAE)** : BCE de reconstruction + β · divergence KL, avec β = 1.5
- **Entraînement** : Adam (lr = 1e-4), 10 époques, batch de 64

## Résultats

**Courbe d'apprentissage**

![Training loss](images/training_loss.png)

**Reconstructions** (en haut : originales, en bas : reconstruites)

![Reconstructions](images/reconstructions.png)

**Espace latent 2D** : grâce à la KL, il est centré autour de 0 et compact (environ -2 à 2.5), contre 0 à 50 pour l'autoencodeur classique. Chaussures, sacs, pantalons et hauts occupent des zones distinctes.

![Latent space](images/latent_space.png)

**Génération** à partir de z ~ N(0, 1)

![Generated samples](images/generated_samples.png)

**Points choisis à la main** dans l'espace latent

![Manual latent points](images/manual_latent_points.png)

L'espace latent est plus continu que celui d'un autoencodeur, donc les tirages aléatoires donnent plus souvent une image réaliste. Il reste cependant des zones sans données d'entraînement, qui produisent des images peu reconnaissables.

## Lancer le notebook

Ouvrir `Brosset_TP_1_2_VAE.ipynb` dans [Google Colab](https://colab.research.google.com/) (GPU conseillé). Le jeu de données est téléchargé automatiquement par `torchvision`.