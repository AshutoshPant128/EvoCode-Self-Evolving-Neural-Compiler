#include <stdio.h>
#include <stdlib.h>

#define TABLE_SIZE 4096
typedef struct Node { int key; int val; struct Node *next; } Node;
Node *table[TABLE_SIZE];

unsigned int hash(int key) { return (unsigned int)(key * 2654435761u) % TABLE_SIZE; }

void insert(int key, int val) {
    unsigned int h = hash(key);
    Node *n = malloc(sizeof(Node));
    n->key = key; n->val = val; n->next = table[h]; table[h] = n;
}

int lookup(int key) {
    unsigned int h = hash(key);
    Node *n = table[h];
    while (n) { if (n->key == key) return n->val; n = n->next; }
    return -1;
}

int main() {
    for (int i = 0; i < TABLE_SIZE; i++) table[i] = 0;
    for (int i = 0; i < 500000; i++) insert(i, i * 2);
    long sum = 0;
    for (int i = 0; i < 500000; i++) sum += lookup(i);
    printf("%ld\n", sum);
    return 0;
}
