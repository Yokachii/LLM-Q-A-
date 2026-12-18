main : perceptron.o main.o dataset.o use chat train file.o token.o attention.o
	gcc -Wall -Wextra -O3 -ffast-math -Wall -Wextra -o perceptron perceptron.o main.o dataset.o file.o token.o attention.o -lm

chat : perceptron.o use.o dataset.o file.o token.o attention.o chat.o
	gcc -Wall -Wextra -O3 -ffast-math -Wall -Wextra -o chat perceptron.o chat.o dataset.o file.o token.o attention.o -lm

use : perceptron.o use.o dataset.o file.o token.o attention.o 
	gcc -Wall -Wextra -O3 -ffast-math -Wall -Wextra -o use perceptron.o use.o dataset.o file.o token.o attention.o -lm

train : perceptron.o train.o dataset.o file.o token.o attention.o 
	gcc -Wall -Wextra -O3 -ffast-math -Wall -Wextra -o train perceptron.o train.o dataset.o file.o token.o attention.o -lm

perceptron.o : ./src/perceptron.c ./include/perceptron.h ./include/dataset.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o perceptron.o ./src/perceptron.c

attention.o : ./src/attention.c ./include/attention.h ./include/dataset.h ./include/file.h ./include/perceptron.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o attention.o ./src/attention.c

file.o : ./src/file.c ./include/file.h ./include/dataset.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o file.o ./src/file.c

token.o : ./src/token.c ./include/token.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o token.o ./src/token.c

dataset.o : ./src/dataset.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o dataset.o ./src/dataset.c

main.o : ./src/main.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o main.o ./src/main.c

chat.o : ./src/chat.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o chat.o ./src/chat.c

use.o : ./src/use.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o use.o ./src/use.c

train.o : ./src/train.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -Wall -Wextra -c -O3 -ffast-math -Wall -Wextra -o train.o ./src/train.c

clean : 
	rm -f *.o
	rm -f perceptron
	rm -f use