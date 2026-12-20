#include "../include/dataset.h"
#include "../include/perceptron.h"
#include "../include/file.h"
#include "../include/token.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char *argv[]) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <modele_path> [taille=300] [temp=0.7] [graine]\n", argv[0]); return 1; }
    int taille = (argc > 2) ? atoi(argv[2]) : 300;
    double temp = (argc > 3) ? (double)atof(argv[3]) : 0.7f;
    srand((argc > 4) ? (unsigned)strtoul(argv[4], NULL, 10) : (unsigned)time(NULL));

    Modele *m = charger_modele(argv[1]);
    if (m == NULL) { fprintf(stderr, "Erreur : impossible de charger '%s'\n", argv[1]); return 1; }
    Reseau *net = m->net;
    Vocab *voc = m->voc;
    int *amorce = malloc(m->N * sizeof(int));

    display_token(voc->tk);

    char question[1024], prompt[1200];
    printf("Question > ");
    while (fgets(question, sizeof question, stdin) && question[0] != '\n') {
        question[strcspn(question, "\n")] = '\0';
        snprintf(prompt, sizeof prompt, "Q: %s\nR: ", question);
        
        encoder_amorce(voc, prompt, m->N, amorce);
        // bpe_decode_o(m->voc->tk,amorce);
        afficher_attention(m, amorce);
        generer_f(m, taille, temp, amorce, stdout);
        printf("Question > ");
    }
    free(amorce);
    free_modele(m); free_network(net); free_vocab(voc);
    return 0;
}