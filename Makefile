main : perceptron.o main.o dataset.o use train test file.o
	gcc -O3 -ffast-math -Wall -Wextra -o perceptron perceptron.o main.o dataset.o file.o -lm

use : perceptron.o use.o dataset.o file.o 
	gcc -O3 -ffast-math -Wall -Wextra -o use perceptron.o use.o dataset.o file.o -lm

test : perceptron.o test.o dataset.o file.o 
	gcc -O3 -ffast-math -Wall -Wextra -o test perceptron.o test.o dataset.o file.o -lm

train : perceptron.o train.o dataset.o file.o 
	gcc -O3 -ffast-math -Wall -Wextra -o train perceptron.o train.o dataset.o file.o -lm

perceptron.o : ./src/perceptron.c ./include/perceptron.h ./include/dataset.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o perceptron.o ./src/perceptron.c

file.o : ./src/file.c ./include/file.h ./include/dataset.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o file.o ./src/file.c

dataset.o : ./src/dataset.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o dataset.o ./src/dataset.c

main.o : ./src/main.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o main.o ./src/main.c

use.o : ./src/use.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o use.o ./src/use.c

test.o : ./src/test.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o test.o ./src/test.c

train.o : ./src/train.c ./include/dataset.h ./include/perceptron.h ./include/file.h
	gcc -c -O3 -ffast-math -Wall -Wextra -o train.o ./src/train.c

clean : 
	rm -f *.o
	rm -f perceptron
	rm -f use