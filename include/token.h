#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdio.h>

typedef struct {
    int V; // taille du vocabulaire = nb_base + nb_merges
    int nb_base; // octets distincts vus à l'entraînement (ids 0..nb_base-1)
    int nb_merges; // fusions apprises (ids nb_base..V-1)
    int base_id[256]; // lettre -> id de base, ou -1 s'il n'est pas dans le vocabulaire
    int *ml, *mr; // fusion, un token d'id nb_merge = 1 est trouvé par (ml[1], mr[1]) ou ml et mr donnent les id des char ou token impliqué
    unsigned char **str; // str[id] : str du token
    int *len; // len[id] : longueur en octets du token sous forme de str
    int *rank; // rank[a*V + b] = k (l'id du token dans str) si (a,b) est la fusion k, sinon -1
} Tokenizer;

void bpe_decode_o(const Tokenizer *t, const int *tok, long n);
Tokenizer *bpe_train(const unsigned char *txt, long n, int V_cible);
long bpe_encode(const Tokenizer *t, const unsigned char *txt, long n, int *out);  // out : capacité n ; retourne le nb de tokens
void bpe_decode(const Tokenizer *t, const int *tok, long n, FILE *o);
int bpe_save(const Tokenizer *t, const char *path);
Tokenizer *bpe_load(const char *path);
void bpe_free(Tokenizer *t);
void display_token(Tokenizer *t);

#endif