#include <stdio.h>
#include <string.h>
#include <limits.h>

#define V 3000
#define MAX_EDGES 30000

int adj[MAX_EDGES], adj_start[V + 1], weight[MAX_EDGES];
int dist[V], visited[V];

int extract_min(int n) {
    int u = -1, min_d = INT_MAX;
    for (int i = 0; i < n; i++) {
        if (!visited[i] && dist[i] < min_d) { min_d = dist[i]; u = i; }
    }
    return u;
}

int main() {
    int edge_count = 0;
    int edges_per_node[V];
    memset(edges_per_node, 0, sizeof(edges_per_node));

    int temp_adj[MAX_EDGES], temp_src[MAX_EDGES], temp_w[MAX_EDGES];
    for (int i = 0; i < V; i++) {
        for (int k = 0; k < 10; k++) {
            int j = (i * 41 + k * 67 + 11) % V;
            if (j != i && edge_count < MAX_EDGES) {
                temp_src[edge_count] = i;
                temp_adj[edge_count] = j;
                temp_w[edge_count] = (i + j + k) % 100 + 1;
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
        adj[pos[temp_src[e]]] = temp_adj[e];
        weight[pos[temp_src[e]]] = temp_w[e];
        pos[temp_src[e]]++;
    }

    long total = 0;
    for (int src = 0; src < 5; src++) {
        for (int i = 0; i < V; i++) { dist[i] = INT_MAX; visited[i] = 0; }
        dist[src] = 0;
        for (int iter = 0; iter < V; iter++) {
            int u = extract_min(V);
            if (u == -1) break;
            visited[u] = 1;
            for (int e = adj_start[u]; e < adj_start[u+1]; e++) {
                int v = adj[e], w = weight[e];
                if (!visited[v] && dist[u] + w < dist[v])
                    dist[v] = dist[u] + w;
            }
        }
        for (int i = 0; i < V; i++) if (dist[i] != INT_MAX) total += dist[i];
    }
    printf("%ld\n", total);
    return 0;
}
