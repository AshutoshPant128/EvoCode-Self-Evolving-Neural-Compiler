#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V 10000
#define MAX_EDGES 50000

int adj[MAX_EDGES], adj_start[V + 1];
int queue_buf[V], visited[V], dist[V];

int main() {
    int edge_count = 0;
    int edges_per_node[V];
    memset(edges_per_node, 0, sizeof(edges_per_node));

    /* Build adjacency list */
    int temp_adj[MAX_EDGES], temp_src[MAX_EDGES];
    for (int i = 0; i < V; i++) {
        for (int k = 0; k < 5; k++) {
            int j = (i * 31 + k * 97 + 13) % V;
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

    long total_dist = 0;
    for (int start = 0; start < 100; start++) {
        memset(visited, 0, sizeof(visited));
        memset(dist, -1, sizeof(dist));
        int front = 0, back = 0;
        queue_buf[back++] = start;
        visited[start] = 1; dist[start] = 0;
        while (front < back) {
            int u = queue_buf[front++];
            for (int e = adj_start[u]; e < adj_start[u+1]; e++) {
                int v = adj[e];
                if (!visited[v]) {
                    visited[v] = 1;
                    dist[v] = dist[u] + 1;
                    queue_buf[back++] = v;
                }
            }
        }
        for (int i = 0; i < V; i++) if (dist[i] >= 0) total_dist += dist[i];
    }
    printf("%ld\n", total_dist);
    return 0;
}
