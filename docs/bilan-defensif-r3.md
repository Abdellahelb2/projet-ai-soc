# Bilan défensif R3 en cinq tours

L’évaluation porte sur le rappel du détecteur Blue sur les 15 937 flux du jeu de test UNSW-NB15 v2. Le rappel mesure la proportion des flux malveillants que le détecteur a signalés.

| Tour | Évaluation ou changement côté Blue | Résultat |
| --- | --- | --- |
| 1 | Évaluation du MLP Blue face au raccourci lié au TTL | Le rappel passe de 0,811 à 0,595. |
| 2 | Évaluation d’E5 après retrait des variables TTL | Le rappel reste à 0,815 lors de cette évaluation. |
| 3 | Évaluation d’E5 sous perturbations contraintes, aux budgets de +50 % et +100 % | Le rappel atteint respectivement 0,712 et 0,651. |
| 4 | Évaluation sur les données propres après entraînement adversarial d’E5, simulé par l’équipe Red avec le pipeline et le réglage du seuil de l’équipe Blue | Le rappel est de 0,802. Le taux de faux positifs passe de 6,0 % à 5,4 %. |
| 5 | Évaluation adaptative du modèle réentraîné, aux budgets de +50 % et +100 % | Le rappel atteint respectivement **0,774** et **0,757**. |

Le rappel de **0,90** a été obtenu en réutilisant les exemples du tour 3 sur le modèle réentraîné. Cette réutilisation surestime la robustesse mesurée face à une évaluation adaptative. Les chiffres à retenir pour cette dernière sont ceux du tour 5.

Le [README de l’équipe Blue](../blue%20teaming/README.md#vérification-locale-du-détecteur-e5) documente la vérification locale du modèle E5 avant réentraînement.
