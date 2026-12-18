#ifndef DATASET_H
#define DATASET_H

#define ACT_SOFTMAX 1
#define ACT_TANH 2
#define ACT_SIG 3

#include "./token.h"
#include "./attention.h"

typedef struct couche_s
{
    double *b;
    int act; // <- SOFTAMAX - SIGMOID - TANH
    int dim;
    double taux;
    double **poids;
    int nb_neuronnes;
} Couche;

typedef struct reseau_s {
    int nb_layer;
    Couche **Layers;
} Reseau;

typedef struct {
    int V;                       // nombre de caractères distincts
    int d;                       // taille du vecteur de chaque caractère
    // int *dic;                // caractère -> indice, -1 si absent
    // unsigned char *dic_inv;  // indice -> caractère
    double **emb;                 // emb[indice][j] : V lignes de d doubles (appris)
    Tokenizer *tk;    // propriété du Vocab
} Vocab; // <- table d'embeding + vocab

typedef struct {
    int n;                      // nombre de tokens
    int *tok;         // n indices <- contient des indices de caractères (0..V-1)
    Vocab *voc; // Lien vers le vocabulaire
} Texte;

typedef struct {
    char *name;
    int N;                  // taille du contexte
    Vocab *voc;             // Vocab (V, d, emb)
    Reseau *net;            // Reseau (Layers[0..L-2] : tanh ; Layers[L-1] : softmax)
    int nbEpoque;
    int nbTraining;
    double version;


    double *x;               // N*d : entrée du réseau
    double *dx;              // N*d : gradient sur l'entrée
    double **a;              // a[l] : sortie de la couche l
    double **delta;          // delta[l] : même taille que a[l]

    int NL;                  // fenêtre plate (derniers tokens lus par le MLP)
    Attention *att;          // NULL = sans attention
} Modele; // On alloue une fois les tableaux de travail pour le modèle, pour éviter de réallouer à chaque update.

Texte *new_text(int n, Vocab *voc);

void free_text(Texte *t);
void free_vocab(Vocab *v);

Texte *load_texte(char *path, Vocab **v, int d, int V_cible);
Vocab *construire_vocab(const char *path, int d);
Texte *encoder_texte(const char *path, Vocab *voc);

Vocab *new_vocab(Tokenizer *tk, int d);

void display_Vocab(Vocab v);


double sigmoide(double z);

void split_texte(Texte *t, Texte **train, Texte **test, double ratio);

#endif