C'est pour moi humain, pour bien comprendre le papier. Ne te base pas dessus !

## **L'idée de départ**

Les modèles de diffusion discrète génèrent du texte ou des images token par token. On part d'une séquence complètement "bruitée" et on la débruite petit à petit. À chaque étape, l'échantillonneur fait un choix entre deux styles. Les auteurs (William Yuan, Sungwon Jeong et Amirali Aghazadeh) partent d'un constat simple. Des transitions très déterministes convergent vite mais accumulent les erreurs, alors que des transitions plus aléatoires convergent plus lentement mais peuvent atteindre une meilleure qualité finale. Si tu connais la diffusion continue, c'est exactement le débat DDIM (déterministe, rapide) contre DDPM (stochastique, plus robuste), transposé au cas discret.

## **Le concept clé : les "transitions redondantes"**

C'est la partie la plus élégante. Imagine deux états x et y, avec de la probabilité qui va de x vers y et aussi de y vers x. La partie commune de ces deux flux échange de la masse entre les deux états sans rien changer aux marginales. À première vue, c'est du mouvement inutile : on fait des allers-retours pour rien. La version "probability flow" (DPF) supprime justement ce flux mutuel et ne garde que le flux net, et les auteurs prouvent qu'elle préserve quand même les marginales.

La thèse du papier, c'est que ces allers-retours "inutiles" servent en fait à corriger les erreurs. Leur analyse en théorie de l'information montre que ces transitions redondantes, qui échangent de la masse de façon symétrique entre états, contractent les erreurs d'échantillonnage de manière prouvable. L'intuition : si le modèle se trompe à une étape, un peu de brassage aléatoire donne au processus une chance de "revenir en arrière" et de se rattraper. Une trajectoire déterministe, elle, garde ses erreurs pour toujours.

Un détail important qui explique beaucoup de choses : en diffusion "masquée", les tokens ne peuvent qu'entrer dans l'état masque sans jamais en sortir, alors qu'en diffusion uniforme chaque état peut aller vers n'importe quel autre. Du coup, le masquage n'a aucun flux mutuel, contrairement à l'uniforme. Autrement dit, les modèles masqués (les plus populaires en ce moment pour le texte) n'ont naturellement pas ce mécanisme d'autocorrection.

## **La théorie en trois temps**

- Le théorème 3.1 compare la vitesse à laquelle les erreurs se contractent dans le processus "avant" : le masquage correspond au pire cas, et l'uniforme contracte plus fortement quand l'alphabet est petit.
- Le théorème 3.2 regarde le processus inverse : ajouter de la stochasticité revient à composer l'étape déterministe avec des noyaux "correcteurs", ce qui peut réduire le coefficient de contraction.
- Le théorème 3.3 donne le compromis : plus de stochasticité réduit l'erreur accumulée mais amplifie l'erreur du modèle, donc il existe un niveau optimal. C'est le message principal : ni tout déterministe, ni tout aléatoire.

## **La méthode pratique : DCRS**

À partir de ça, ils proposent Discrete Churn and Restart Sampling. Pas besoin de réentraîner quoi que ce soit, ça tourne par-dessus un modèle déjà entraîné. Deux ingrédients, tous deux empruntés à la diffusion continue (le "churn" d'EDM de Karras et le "Restart sampling") :

- **Restart** : arrivé dans une fenêtre de temps donnée, l'échantillonneur saute en avant (on re-bruite) avec le noyau en forme fermée, puis refait les étapes inverses. Le saut avant ne coûte aucun appel au réseau, seules les étapes inverses en coûtent.
- **Churn** : avant chaque étape inverse dans la fenêtre, on pousse légèrement l'état vers l'avant, avec un γ d'environ 10⁻³ qui marche le mieux.

En gros : on fait volontairement un petit pas en arrière pour mieux repartir.

## **Les résultats**

Sur les images, c'est convaincant pour le régime "peu d'étapes". Sur CIFAR10, DCRS atteint un FID de 10,80 avec 26 évaluations du réseau, contre 33,66 au mieux pour DPF avec 32. Sur CelebA, DCRS fait 15,90 avec 54 évaluations, mieux que le τ-leaping à 17,08 avec 512. Attention quand même : sur CIFAR10, le τ-leaping avec 512 évaluations reste meilleur, à 6,09. Donc DCRS ne bat pas tout le monde en qualité absolue, il améliore le rapport vitesse/qualité.

Sur le texte, c'est nettement moins net : les résultats sont plus mitigés et dépendent du processus de corruption et de la procédure d'échantillonnage. Par exemple, les gains d'autocorrection de ReMDM s'affaiblissent sans nucleus sampling, et MDLM simple avec 1024 étapes a la meilleure perplexité générative.

## **Mon avis sur les limites**

- Il faut régler le niveau et le calendrier de stochasticité, et les hyperparamètres de la diffusion continue ne se transposent pas bien.
- L'essentiel de l'analyse rigoureuse est en une dimension, et les expériences sur images utilisent un processus de corruption différent de ceux (uniforme et masqué) que la théorie analyse. Il y a donc un écart entre ce qui est prouvé et ce qui est testé.
- Le texte et l'annexe se contredisent sur quelques détails, comme le nombre d'échantillons utilisés pour le FID (50K à un endroit, 10K ailleurs). C'est une v1, ça sera peut-être corrigé.

## **En une phrase**

L'aléatoire dans l'échantillonnage n'est pas que du bruit : les allers-retours symétriques entre états agissent comme un code correcteur d'erreurs. En dosant cet aléatoire au bon endroit, on peut générer des images avec beaucoup moins d'étapes. Pour le texte, et surtout avec les modèles masqués, la question reste ouverte.

Si tu veux, je peux détailler un des théorèmes ou expliquer pourquoi le masquage est le "pire cas" de contraction.