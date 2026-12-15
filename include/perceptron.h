#include <stdio.h> 


#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include "dataset.h"
#include "file.h"

Modele *new_modele(int n, Vocab *voc, Reseau *net);

void free_modele(Modele *m);

void free_network(Reseau *n);

void display_network(Reseau n);

Reseau *new_network(int nb_couche_cache, int nb_neuronnes_ch, double taux, int dimE, int dimO);

Couche *new_layer(int dim, double taux, int nb_neuronnes, int act);

void free_layer(Couche *p);

void free_layer(Couche *p);

void display_perceptron(Couche p);

void generer(Modele *m, int longueur, double temperature, const int *amorce);

void generer_f(Modele *m, int longueur, double temperature, const int *amorce, FILE *o);

void train_modele(Modele *m, const Texte *train, const Texte *val, int epoques, double taux0, char *best_path, int NbDisplayPerEpoque);

double calc_perte(Modele *m, const Texte *t, int pas);

double update_modele(Modele *m, int *ctx, int cible);

void encoder_amorce(const Vocab *voc, const char *texte, int N, int *out);

void displayPerfs(Modele *m, const Texte *t);

#endif