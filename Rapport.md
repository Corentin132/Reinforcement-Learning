# Rapport sur les Modèles d'Apprentissage par Renforcement

## Table des matières
1. [Introduction](#introduction)
2. [Q-Learning Classique](#q-learning-classique)
3. [Deep Q-Learning](#deep-q-learning)
4. [DDPG (Deep Deterministic Policy Gradient)](#ddpg)
5. [Outils de Visualisation et d'Entraînement](#outils-de-visualisation-et-dentraînement)
6. [Conclusion](#conclusion)

## Introduction

Ce rapport présente les différents modèles d'apprentissage par renforcement implémentés dans ce projet. L'apprentissage par renforcement est une branche de l'intelligence artificielle qui permet à un agent d'apprendre à prendre des décisions optimales en interagissant avec son environnement. Nous allons explorer trois approches principales : le Q-Learning classique, le Deep Q-Learning et le DDPG.

### Concepts Fondamentaux

Avant de plonger dans les détails des implémentations, rappelons quelques concepts clés :

- **État (State)** : La représentation de la situation actuelle de l'environnement
- **Action (Action)** : Les choix possibles pour l'agent
- **Récompense (Reward)** : Le feedback numérique de l'environnement
- **Politique (Policy)** : La stratégie de l'agent pour choisir les actions
- **Valeur (Value)** : L'estimation de la récompense future attendue

## Q-Learning Classique

### Théorie
Le Q-Learning est un algorithme d'apprentissage par renforcement qui utilise une table Q pour stocker les valeurs d'état-action. La table Q représente la qualité d'une action dans un état donné. L'algorithme met à jour ces valeurs en utilisant la formule de Bellman :

Q(s,a) = Q(s,a) + α[r + γ max(Q(s',a')) - Q(s,a)]

Où :
- Q(s,a) est la valeur actuelle de l'état-action
- α est le taux d'apprentissage
- r est la récompense immédiate
- γ est le facteur d'actualisation
- max(Q(s',a')) est la valeur maximale pour le prochain état

### Hyperparamètres
Les hyperparamètres principaux du Q-Learning sont :
- **Taux d'apprentissage (α)** : Contrôle la vitesse d'apprentissage (par défaut : 0.1)
- **Facteur d'actualisation (γ)** : Détermine l'importance des récompenses futures (par défaut : 0.90)
- **Epsilon (ε)** : Probabilité d'exploration (par défaut : 0)
- **Taux de décroissance d'epsilon** : Contrôle la réduction de l'exploration (par défaut : 0.99)
- **Epsilon minimum** : Valeur minimale d'exploration (par défaut : 0.01)

### Implémentation
Dans notre code, la classe `QTableDiscrete` implémente le Q-Learning classique pour des espaces d'états et d'actions discrets. Elle utilise une table NumPy pour stocker les valeurs Q et met à jour ces valeurs à chaque étape d'apprentissage.

#### Caractéristiques clés :
- Utilisation d'une table NumPy pour stocker les valeurs Q
- Mise à jour en ligne des valeurs Q
- Exploration ε-greedy
- Support des espaces d'états et d'actions discrets
- Sauvegarde/chargement du modèle au format .npy

## Deep Q-Learning

### Théorie
Le Deep Q-Learning (DQL) est une extension du Q-Learning qui utilise des réseaux de neurones profonds pour approximer la fonction de valeur Q. Cette approche permet de gérer des espaces d'états continus et de grande dimension.

Les principales innovations du DQL sont :
1. L'utilisation d'un réseau de neurones pour approximer Q(s,a)
2. L'utilisation d'une mémoire de replay pour stocker et réutiliser les expériences passées
3. L'utilisation d'un réseau cible pour stabiliser l'apprentissage

### Architecture du Réseau
Notre implémentation `DQLAgentDiscreteAction` utilise une architecture de réseau de neurones avec :
- **Couche d'entrée** : Dimension égale à la taille de l'état
- **Première couche cachée** : 24 neurones avec activation tanh
- **Couche de sortie** : Dimension égale au nombre d'actions, activation linéaire

### Hyperparamètres
- **Taille du batch** : 64 (par défaut)
- **Taille de la mémoire** : 1000 (par défaut)
- **Taux d'apprentissage** : 0.001 (par défaut)
- **Facteur d'actualisation** : 0.90 (par défaut)

### Mécanismes d'Apprentissage
1. **Mémoire de Replay** :
   - Stocke les expériences (état, action, récompense, état suivant)
   - Permet de réutiliser les expériences passées
   - Améliore la stabilité de l'apprentissage

2. **Réseau Cible** :
   - Copie périodique du réseau principal
   - Réduit la corrélation entre les prédictions et les cibles
   - Stabilise l'apprentissage

3. **Exploration** :
   - Stratégie ε-greedy
   - Décroissance exponentielle de ε
   - Valeur minimale pour maintenir l'exploration

## DDPG (Deep Deterministic Policy Gradient)

### Théorie
Le DDPG est un algorithme d'apprentissage par renforcement qui combine les avantages du Deep Q-Learning avec les politiques déterministes. Il est particulièrement adapté pour les environnements à action continue.

Les composants clés du DDPG sont :
1. Un acteur (Actor) qui apprend une politique déterministe
2. Un critique (Critic) qui évalue la valeur des actions
3. Des réseaux cibles pour l'acteur et le critique
4. Un processus de bruit Ornstein-Uhlenbeck pour l'exploration

### Architecture des Réseaux

#### Architecture de l'Acteur
- **Entrée** : État (dimension de l'espace d'état)
- **Couche cachée 1** : 512 neurones avec ReLU
- **Couche cachée 2** : 256 neurones avec ReLU
- **Sortie** : Actions avec tanh (scalées à l'espace d'action)

#### Architecture du **Critique**
- **Entrées** : 
  - État (dimension de l'espace d'état)
  - Action (dimension de l'espace d'action)
- **Couche cachée 1** : 512 neurones avec ReLU
- **Couche cachée 2** : 256 neurones avec ReLU
- **Sortie** : Valeur Q (scalaire)

### Hyperparamètres
- **Taille du batch** : 100 (par défaut)
- **Taille de la mémoire** : 100000 (par défaut)
- **Taux d'apprentissage de l'acteur** : 0.001 (par défaut)
- **Taux d'apprentissage du critique** : 0.002 (par défaut)
- **Facteur d'actualisation** : 0.99 (par défaut)
- **Tau** : 0.005 (taux de mise à jour des réseaux cibles)

### Mécanismes d'Exploration
Le DDPG utilise un processus de bruit Ornstein-Uhlenbeck pour l'exploration :
- **Paramètres du bruit** :
  - Theta : 0.15 (vitesse de retour à la moyenne)
  - DT : 0.1 (pas de temps)
  - Écart-type initial : 0.2
  - Taux de décroissance : 0.995
  - Écart-type minimum : 0.01

### Processus d'Apprentissage
1. **Mise à jour du Critique** :
   - Calcul des valeurs cibles avec le réseau cible
   - Minimisation de l'erreur quadratique moyenne
   - Mise à jour des poids du critique

2. **Mise à jour de l'Acteur** :
   - Maximisation de la valeur Q prédite
   - Mise à jour des poids de l'acteur
   - Mise à jour douce des réseaux cibles

## Outils de Visualisation et d'Entraînement

### Interface de Contrôle
Le projet inclut une interface graphique interactive (`MultiLivePlot`) qui permet de :
- Visualiser les métriques en temps réel
- Contrôler l'entraînement (pause/reprise)
- Ajuster les paramètres
- Sauvegarder/charger les modèles

### Métriques Visualisées
- Récompense par épisode
- Durée des épisodes
- Décroissance d'epsilon
- Nombre d'étapes par épisode

### Fonctionnalités Avancées
- Sauvegarde/chargement des modèles
- Contrôle de la vitesse d'entraînement
- Visualisation en temps réel
- Interface utilisateur intuitive

## Conclusion

Ce projet implémente trois approches différentes d'apprentissage par renforcement, chacune adaptée à différents types de problèmes :

1. **Q-Learning Classique** : Idéal pour les problèmes simples avec des espaces d'états et d'actions discrets
2. **Deep Q-Learning** : Adapté aux problèmes plus complexes avec des espaces d'états continus
3. **DDPG** : Spécialement conçu pour les environnements à action continue

Chaque implémentation inclut des fonctionnalités avancées comme :
- La sauvegarde et le chargement des modèles
- Des visualisations en temps réel de l'apprentissage
- Des mécanismes d'exploration adaptatifs
- Des interfaces utilisateur interactives pour le contrôle de l'entraînement

Ces implémentations offrent une base solide pour l'expérimentation et l'apprentissage des concepts fondamentaux de l'apprentissage par renforcement. La modularité du code permet d'étendre facilement les fonctionnalités et d'adapter les algorithmes à de nouveaux environnements. 