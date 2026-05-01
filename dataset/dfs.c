#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V 10000
#define MAX_EDGES 50000

int adj[MAX_EDGES], adj_start[V + 1];
int stack_buf[V], visited[V];

int main() {
    int edge_count = 0;
    int edges_per_node[V];
    memset(edges_per_node, 0, sizeof(edges_per_node));

    int temp_adj[MAX_EDGES], temp_src[MAX_EDGES];
    for (int i = 0; i < V; i++) {
        for (int k = 0; k < 5; k++) {
            int j = (i * 37 + k * 101 + 7) % V;
            if (j != i && edge_count < MAX_EDGES) {
                temp_src[edge_count] = i;
                temp_adj[edge_count] = j;
                edges_per_node[i]++;
                edge_count++;
            }
        }
    }
    adj_start[0] = 0;
    for (int i = 1; i <= V; i++) adj_start[i] = adj_start[i-1] + edges_per_node[i-1];
    int pos[V];
    memcpy(pos, adj_start, V * sizeof(int));
    for (int e = 0; e < edge_count; e++) {
        adj[pos[temp_src[e]]++] = temp_adj[e];
    }

    long total_visited = 0;
    for (int start = 0; start < 200; start++) {
        memset(visited, 0, sizeof(visited));
        int top = 0;
        stack_buf[top++] = start;
        int count = 0;
        while (top > 0) {
            int u = stack_buf[--top];
            if (visited[u]) continue;
            visited[u] = 1;
            count++;
            for (int e = adj_start[u]; e < adj_start[u+1]; e++) {
                int v = adj[e];
                if (!visited[v]) stack_buf[top++] = v;
            }
        }
        total_visited += count;
    }
    printf("%ld\n", total_visited);
    return 0;
}
