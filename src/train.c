#include "../include/dataset.h"
#include "../include/perceptron.h"
#include <stdlib.h>
#include <time.h>
#include <math.h>

int main(int argc, char *argv[]) {

    if (argc<4) {
        fprintf(stderr, "Usage: %s <modele_path> <text_path> <save_path> <nb_epoques> <learning_rate_base> <train_ratio> <HumanOutput> <graine>\n", argv[0]);
        fprintf(stderr, "Example: %s ./modeles/Second/best.txt ./datasets/full.txt ./modeles/Second 20 0.04 0.8 1 725462\n", argv[0]);
        return 1;
    }

    char *model_path = argv[1];
    char *text_path = argv[2];
    char *savepath = argv[3];

    char best_path[512], last_path[512], log_path[512];
    snprintf(best_path, sizeof best_path, "%s/best.txt", savepath);
    snprintf(last_path, sizeof last_path, "%s/last.txt", savepath);
    snprintf(log_path,  sizeof log_path,  "%s/log.txt", savepath);

    int nb_epoques = (argc > 4) ? atoi(argv[4]) : 10;
    double taux = (argc > 5) ? atof(argv[5]) : 0.03;
    double train_ratio = (argc > 6) ? atof(argv[6]) : 0.8;
    int HumanOutput = (argc > 7) ? atoi(argv[7]) : 1;
    unsigned int seed = (argc > 8) ? (unsigned int)strtoul(argv[8], NULL, 10) : (unsigned int)time(NULL);
    
    srand(seed);
    if(HumanOutput==1) printf("Graine : %u\n", seed);

    
    Modele *m = charger_modele(model_path);
    if (m == NULL) {
        fprintf(stderr, "Erreur : impossible de charger le modèle '%s'\n", model_path);
        return 1;
    }
    Vocab *voc = m->voc;
    Reseau *net = m->net;

    Texte *text_l = encoder_texte(text_path, voc);
    if (text_l == NULL) {
        free_modele(m);
        free_network(net);
        free_vocab(voc);
        return 1;
    }
    Texte *tr, *tt;
    split_texte(text_l, &tr, &tt, train_ratio);

    int isFreed = 0;

    if(tt->n==0){
        free_text(tt);
        tt=tr;
        isFreed=1;
    }

    // Train
    train_modele(m,tr,tt,nb_epoques,taux,savepath,20);


    if(isFreed==0){
        free_text(tt);
    }

    free_modele(m);
    free_network(net);
    free_text(tr);
    free_vocab(voc);
    return 0;
}