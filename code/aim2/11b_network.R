# Aim 2 (protocol v0.4, section 5.7.7), step 11b. Communities and layout of the STRING network (R igraph).
#
# Network     nodes and edges from 11a (union of the five dimensions' M1 FDR proteins; STRING score >= 700),
#             unweighted.
# Components  connected components; only those with >= 5 nodes are drawn; isolated nodes and smaller components
#             are counted.
# Communities Louvain (cluster_louvain, resolution 1, fixed seed) on the whole network; modularity Q reported.
#             Each community with >= 10 proteins: over-representation analysis with the settings of 5.7.6
#             (_enrich_common.R), named by its most significant set.
# Layout      grouped (display only): each Louvain community of the components with >= 5 nodes laid out on its own
#             (Fruchterman-Reingold, layout_with_fr, fixed seed) in a unit disc (x_local, y_local); the figure script
#             (13_figure3.py, Fig. 3c) packs the community discs, radius ~ sqrt(size).
#
# Output  results/aim2/supplementary_data/network_nodes.csv (columns component, component_size, community, x_local, y_local added),
#         network_communities.csv, network_community_annotation.csv
# Run from the project root:  Rscript code/aim2/11b_network.R

suppressPackageStartupMessages(library(igraph))
source("code/aim2/_enrich_common.R")
SUP <- "results/aim2/supplementary_data"; TAB <- "results/aim2/tables"
N <- fread(file.path(SUP, "network_nodes.csv")); E <- fread(file.path(SUP, "network_edges.csv"))
g <- igraph::graph_from_data_frame(E[, .(gene1, gene2)], directed = FALSE, vertices = N[, .(gene)])
cmp <- igraph::components(g)
N[, `:=`(component = cmp$membership, component_size = cmp$csize[cmp$membership])]
set.seed(20261130)
lv <- igraph::cluster_louvain(g, resolution = 1)
N[, community := as.integer(igraph::membership(lv))]
Q <- igraph::modularity(lv)
# renumber communities by size among nodes with an edge (isolated nodes keep their own community, set to 0)
cs <- N[component_size > 1, .N, by = community][order(-N)]
cs[, new := seq_len(.N)]
N[, community := cs$new[match(community, cs$community)]]
N[is.na(community), community := 0L]
big <- N[component_size >= 5, gene]
# layout (display only): each community of the drawn component laid out on its own (Fruchterman-Reingold, fixed
# seed), centred, scaled so that 90% of its nodes lie within the unit disc, outliers pulled onto the disc edge;
# the figure script packs the communities (x_local, y_local)
N[, `:=`(x_local = NA_real_, y_local = NA_real_)]
for (cm in N[gene %in% big, sort(unique(community))]) {
  v <- N[gene %in% big & community == cm, gene]
  sg <- igraph::induced_subgraph(g, v)
  set.seed(20261130)
  xy <- if (length(v) == 1) matrix(0, 1, 2) else igraph::layout_with_fr(sg, niter = 2000)
  xy <- sweep(xy, 2, colMeans(xy)); r <- sqrt(rowSums(xy^2)); s <- as.numeric(quantile(r, 0.9))
  if (s > 0) { xy <- xy / s; r <- r / s; o <- r > 1; xy[o, ] <- xy[o, , drop = FALSE] / r[o] }
  N[match(igraph::V(sg)$name, gene), `:=`(x_local = xy[, 1], y_local = xy[, 2])]
}
fwrite(N, file.path(SUP, "network_nodes.csv"))
cat("nodes", nrow(N), " edges", nrow(E), " components with >= 5 nodes:", N[component_size >= 5, uniqueN(component)],
    "(", length(big), "nodes ); isolated:", N[component_size == 1, .N], "; in components of 2-4:", N[component_size %between% c(2, 4), .N], "\n")
cat("Louvain modularity Q =", round(Q, 3), "; communities among connected nodes:", nrow(cs), "; sizes:", head(cs$N, 15), "\n")

comm <- N[community > 0, .(size = .N, hubs = paste(gene[hub == 1], collapse = ";"), proteins = paste(gene, collapse = ";"),
                          dims = paste(names(sort(table(unlist(strsplit(dims_M1, "+", fixed = TRUE))), decreasing = TRUE)), collapse = ">")), by = community][order(community)]
L <- lapply(split(N[community > 0, gene], N[community > 0, community]), to_sym)
L <- L[as.character(comm[size >= 10, community])]
names(L) <- paste0("C", names(L))
ann <- data.table()
if (length(L)) {
  ann <- tidy(run_all(L))[p.adjust < 0.05]
  setnames(ann, "Cluster", "community")
  ann <- ann[order(community, p.adjust)]
}
fwrite(ann, file.path(SUP, "network_community_annotation.csv"))
top <- if (nrow(ann)) ann[, .SD[1], by = community][, .(community = as.integer(sub("^C", "", community)), top_set = Description, top_library = library, top_q = p.adjust, top_count = Count)] else data.table(community = integer())
comm <- merge(comm, top, by = "community", all.x = TRUE)
comm[, modularity := Q]
fwrite(comm, file.path(SUP, "network_communities.csv"))
options(width = 220); print(comm[, .(community, size, dims, hubs = substr(hubs, 1, 40), top_set = substr(top_set, 1, 60), top_library, top_q)])
