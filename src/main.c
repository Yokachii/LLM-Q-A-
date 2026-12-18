#include "../include/dataset.h"
#include "../include/perceptron.h"
#include <stdlib.h>
#include <time.h>
#include <math.h>

int main(int argc, char *argv[]) {

    if (argc<3) {
        fprintf(stderr, "Usage: %s <dataset_path> <save_path> <nb_epoques> <learning_rate> <train_ratio> <N> <d> <H> <couches_cache> <HumanOutput> <graine> <V_cible> <NL> <da> <nh>\n", argv[0]);
        fprintf(stderr, "Example: %s ./datasets/corpus.txt ./modeles/QA2/ 20 0.03 0.8 16 16 256 1 1 42 4000\n", argv[0]);
        fprintf(stderr, "Avec attention : ... 42 4000 <NL> <da> <nh>   ex: 32 16 128 1 1 42 4000 4 24 1  (sans les 3 derniers : comme avant)\n");
        return 1;
    }

    char *filepath = argv[1];
    char *savepath = argv[2];

    int nb_epoques = (argc > 3) ? atoi(argv[3]) : 15;
    double taux = (argc > 4) ? atof(argv[4]) : 0.03;
    double train_ratio = (argc > 5) ? atof(argv[5]) : 0.8;
    int N = (argc > 6) ? atoi(argv[6]) : 8;
    int d = (argc > 7) ? atoi(argv[7]) : 10;
    int H = (argc > 8) ? atoi(argv[8]) : 100;
    int nb_couche_cache = (argc > 9) ? atoi(argv[9]) : 1;
    int HumanOutput = (argc > 10) ? atoi(argv[10]) : 1;
    unsigned int seed = (argc > 11) ? (unsigned int)strtoul(argv[11], NULL, 10) : (unsigned int)time(NULL);
    int V_cible = (argc > 12) ? atoi(argv[12]) : 3000;
    int NL = (argc > 13) ? atoi(argv[13]) : N;      // fenêtre plate (défaut : tout le contexte, comme avant)
    int da = (argc > 14) ? atoi(argv[14]) : 0;      // taille de l'attention (0 = sans attention)
    int nh = (argc > 15) ? atoi(argv[15]) : 1;      // nombre de têtes (1 pour l'instant)

    if (nb_epoques < 1 || taux <= 0 || taux > 0.1 || train_ratio <= 0 || train_ratio > 1 || N < 1 || d < 1 || H < 1 || nb_couche_cache < 0 || V_cible < 10 || NL < 1 || NL > N || da < 0 || nh < 1 || (da > 0 && da % nh != 0)) {
        fprintf(stderr, "Arguments invalides (argument oublié ou décalé ?)\n"); return 1;
    }

    creer_dossier(savepath);
    

    srand(seed);   // avant new_network, qui choisie les poids initiaux
    if(HumanOutput==1) printf("Graine : %u\n", seed);

    Vocab *voc;
    Texte *text_l = load_texte(filepath,&voc,d,V_cible); // <- load text & set le nb de caractères distinct dans le text
    if(text_l==NULL) {
        printf("Erreur de chargement du texte");
        return 1;
    }
    int dimE = NL*d + da;     // entrée de la couche 0 : [NL embeddings | c]
    Reseau *n = new_network(nb_couche_cache, H, taux, dimE, voc->V);
    Modele *m = new_modele(N,NL,da,nh,voc,n);
    if (m == NULL) return 1;
    Texte *tr, *tt;

    char best_path[512], last_path[512], log_path[512];
    snprintf(best_path, sizeof best_path, "%s/best.txt", savepath);
    snprintf(last_path, sizeof last_path, "%s/last.txt", savepath);
    snprintf(log_path,  sizeof log_path,  "%s/log.txt", savepath);

    sauver_modele(m, last_path);
    
    split_texte(text_l,&tr,&tt,train_ratio);

    long P = (long)voc->V * d;
    for (int l = 0; l < n->nb_layer; l++) P += (long)n->Layers[l]->nb_neuronnes * (n->Layers[l]->dim + 1);
    if (da > 0) P += 3L*da*d + (long)N*d;     // Wq, Wk, Wv (da x d) + positions P (N x d)
    printf("%ld paramètres, %d tokens d'entraînement => %.1f tokens/paramètre\n", P, tr->n, (double)tr->n / P);

    int isFreed = 0;

    if(tt->n==0){
        free_text(tt);
        tt=tr;
        isFreed=1;
    }

    // Valeurs initiales du modèle :
    printf("perte initiale val = %.4f\n", calc_perte(m, tt, 1));
    printf("ln(V) = %.4f\n", log((double)voc->V));

    // Train
    train_modele(m,tr,tt,nb_epoques,taux,savepath,20);

    if(isFreed==0){
        free_text(tt);
    }

    free_modele(m);
    free_network(n);
    free_text(tr);
    free_vocab(voc);
    return 0;
}


// #include "../include/dataset.h"
// #include "../include/perceptron.h"
// #include <stdlib.h>
// #include <time.h>
// #include <math.h>

// int main(int argc, char *argv[]) {

//     if (argc<3) {
//         fprintf(stderr, "Usage: %s <dataset_path> <save_path> <nb_epoques> <learning_rate> <train_ratio> <N> <d> <H> <couches_cache> <HumanOutput> <graine> <V_cible>\n", argv[0]);
//         fprintf(stderr, "Example: %s ./datasets/corpus.txt ./modeles/QA2/ 20 0.03 0.8 16 16 256 1 1 42 4000\n", argv[0]);
//         return 1;
//     }

//     char *filepath = argv[1];
//     char *savepath = argv[2];

//     int nb_epoques = (argc > 3) ? atoi(argv[3]) : 15;
//     double taux = (argc > 4) ? atof(argv[4]) : 0.03;
//     double train_ratio = (argc > 5) ? atof(argv[5]) : 0.8;
//     int N = (argc > 6) ? atoi(argv[6]) : 8;
//     int d = (argc > 7) ? atoi(argv[7]) : 10;
//     int H = (argc > 8) ? atoi(argv[8]) : 100;
//     int nb_couche_cache = (argc > 9) ? atoi(argv[9]) : 1;
//     int HumanOutput = (argc > 10) ? atoi(argv[10]) : 1;
//     unsigned int seed = (argc > 11) ? (unsigned int)strtoul(argv[11], NULL, 10) : (unsigned int)time(NULL);
//     int V_cible = (argc > 12) ? atoi(argv[12]) : 3000;

//     if (nb_epoques < 1 || taux <= 0 || taux > 0.1f || train_ratio <= 0 || train_ratio > 1 || N < 1 || d < 1 || H < 1 || nb_couche_cache < 0 || V_cible < 10) {
//         fprintf(stderr, "Arguments invalides (argument oublié ou décalé ?)\n"); return 1;
//     }

//     creer_dossier(savepath);
    

//     srand(seed);   // avant new_network, qui choisie les poids initiaux
//     if(HumanOutput==1) printf("Graine : %u\n", seed);

//     Vocab *voc;
//     Texte *text_l = load_texte(filepath,&voc,d,V_cible); // <- load text & set le nb de caractères distinct dans le text
//     if(text_l==NULL) {
//         printf("Erreur de chargement du texte");
//         return 1;
//     }
//     int dimE = N*d;
//     Reseau *n = new_network(nb_couche_cache, H, taux, dimE, voc->V);
//     Modele *m = new_modele(N,voc,n);
//     Texte *tr, *tt;

//     char best_path[512], last_path[512], log_path[512];
//     snprintf(best_path, sizeof best_path, "%s/best.txt", savepath);
//     snprintf(last_path, sizeof last_path, "%s/last.txt", savepath);
//     snprintf(log_path,  sizeof log_path,  "%s/log.txt", savepath);

//     sauver_modele(m, last_path);
    
//     split_texte(text_l,&tr,&tt,train_ratio);

//     long P = (long)voc->V * d;
//     for (int l = 0; l < n->nb_layer; l++) P += (long)n->Layers[l]->nb_neuronnes * (n->Layers[l]->dim + 1);
//     printf("%ld paramètres, %d tokens d'entraînement => %.1f tokens/paramètre\n", P, tr->n, (double)tr->n / P);

//     int isFreed = 0;

//     if(tt->n==0){
//         free_text(tt);
//         tt=tr;
//         isFreed=1;
//     }

//     // Valeurs initiales du modèle :
//     printf("perte initiale val = %.4f\n", calc_perte(m, tt, 1));
//     printf("ln(V) = %.4f\n", log((double)voc->V));

//     // Train
//     train_modele(m,tr,tt,nb_epoques,taux,savepath,20);

//     if(isFreed==0){
//         free_text(tt);
//     }

//     free_modele(m);
//     free_network(n);
//     free_text(tr);
//     free_vocab(voc);
//     return 0;
// }
