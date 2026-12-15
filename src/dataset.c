#include "../include/dataset.h"
#include "../include/perceptron.h"
#include "../include/file.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

void free_text(Texte *t){
    if (t == NULL) return;

    free(t->tok);
    free(t);
}

void free_vocab(Vocab *v){
    if (v == NULL) return;

    if (v->emb != NULL) {
        for (int i = 0; i < v->V; i++) {
            free(v->emb[i]);
        }
    }
    free(v->emb);
    bpe_free(v->tk);
    free(v);
}

Vocab *new_vocab(Tokenizer *tk, int d){
    Vocab *v = malloc(sizeof(Vocab));
    v->tk = tk;
    v->V = tk->V;
    v->d = d;
    v->emb = calloc((size_t)v->V, sizeof(double *));
    for (int i = 0; i < v->V; i++) {
        v->emb[i] = malloc(d * sizeof(double));
        for (int j = 0; j < d; j++) v->emb[i][j] = (double)rand() / RAND_MAX - 0.5f;
    }
    return v;
}

// void display_Vocab(Vocab v){
//     if (v.V < 0 || (v.V > 0 && (v.tk == NULL))) {
//         fprintf(stderr, "Erreur : vocabulaire invalide\n");
//         return;
//     }

//     printf("Vocabulaire (%d caractères) :\n", v.V);
//     for (int i = 0; i < v.V; i++) {
//         unsigned char c = (unsigned char)v.dic_inv[i];

//         printf("  %d : ", i);
//         if (isprint(c)) {
//             printf("'%c'", c);
//         } else {
//             switch (c) {
//                 case '\n':
//                     printf("'\\n'");
//                     break;
//                 case '\r':
//                     printf("'\\r'");
//                     break;
//                 case '\t':
//                     printf("'\\t'");
//                     break;
//                 case '\0':
//                     printf("'\\0'");
//                     break;
//                 default:
//                     printf("'\\x%02X'", (unsigned int)c);
//                     break;
//             }
//         }
//         printf(" (dic[%u] = %d)\n", (unsigned int)c, v.dic[c]);
//     }
// }

static unsigned char *lire_fichier(const char *path, long *n){
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "Erreur : impossible d'ouvrir '%s'\n", path);
        return NULL;
    }
    long size = getFileSize(f);
    unsigned char *buf = malloc((size_t)size + 1);
    if (buf == NULL || fread(buf, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "Erreur : lecture de '%s'\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[size] = '\0';
    *n = size;
    return buf;
}
Texte *encoder_texte(const char *path, Vocab *voc){
    long n = 0;
    unsigned char *buf = lire_fichier(path, &n);
    if (buf == NULL) return NULL;
    int *tok = malloc((size_t)n * sizeof(int));
    long nt = bpe_encode(voc->tk, buf, n, tok);
    free(buf);
    if (nt > 0) tok = realloc(tok, (size_t)nt * sizeof(int));
    Texte *t = malloc(sizeof(Texte));
    t->tok = tok; t->n = (int)nt; t->voc = voc;
    return t;
}


Texte *load_texte(char *path, Vocab **v, int d, int V_cible){
    long n = 0;
    unsigned char *buf = lire_fichier(path, &n);
    if (buf == NULL) return NULL;
    Tokenizer *tk = bpe_train(buf, n, V_cible);
    free(buf);
    if (tk == NULL) return NULL;
    *v = new_vocab(tk, d);
    return encoder_texte(path, *v);
}

double sigmoide(double z){
    return (1 / (1 + exp(-z)));
}


void split_texte(Texte *t, Texte **train, Texte **test, double ratio){
    if (train == NULL || test == NULL) {
        fprintf(stderr, "Erreur : sorties invalides pour split_texte\n");
        return;
    }

    *train = NULL;
    *test = NULL;

    int nTrain = (int)(t->n * ratio);
    int nTest = t->n - nTrain;
    Texte *resTrain = malloc(sizeof(*resTrain));
    Texte *resTest = malloc(sizeof(*resTest));
    if (resTrain == NULL || resTest == NULL) {
        fprintf(stderr, "Erreur : allocation impossible dans split_texte\n");
        free(resTrain);
        free(resTest);
        return;
    }

    resTrain->n = nTrain;
    resTrain->voc = t->voc;
    resTrain->tok = nTrain > 0 ? malloc((size_t)nTrain * sizeof(*resTrain->tok)) : NULL;
    resTest->n = nTest;
    resTest->voc = t->voc;
    resTest->tok = nTest > 0 ? malloc((size_t)nTest * sizeof(*resTest->tok)) : NULL;

    if ((nTrain > 0 && resTrain->tok == NULL) ||
        (nTest > 0 && resTest->tok == NULL)) {
        fprintf(stderr, "Erreur : allocation impossible dans split_texte\n");
        free_text(resTrain);
        free_text(resTest);
        return;
    }

    if (nTrain > 0) {
        memcpy(resTrain->tok, t->tok, (size_t)nTrain * sizeof(*t->tok));
    }
    if (nTest > 0) {
        memcpy(resTest->tok, t->tok + nTrain, (size_t)nTest * sizeof(*t->tok));
    }

    *train = resTrain;
    *test = resTest;
    free_text(t);
};