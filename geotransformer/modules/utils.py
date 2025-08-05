from hashlib import new
from operator import index
from platform import node
import torch
import numpy as np
from geotransformer.modules.ops import index_select, radius_search, pairwise_distance

def calc_ppf_gpu(points, point_normals, patches, patch_normals):
    '''
    Calculate ppf gpu
    points: [n, 3]
    point_normals: [n, 3]
    patches: [n, nsamples, 3]
    patch_normals: [n, nsamples, 3]
    '''
    points = torch.unsqueeze(points, dim=1).expand(-1, patches.shape[1], -1)
    point_normals = torch.unsqueeze(point_normals, dim=1).expand(-1, patches.shape[1], -1)
    vec_d = patches - points #[n, n_samples, 3]
    d = torch.sqrt(torch.sum(vec_d ** 2, dim=-1, keepdim=True)) #[n, n_samples, 1]
    # angle(n1, vec_d)
    y = torch.sum(point_normals * vec_d, dim=-1, keepdim=True)
    x = torch.cross(point_normals, vec_d, dim=-1)
    x = torch.sqrt(torch.sum(x ** 2, dim=-1, keepdim=True))
    angle1 = torch.atan2(x, y) / np.pi

    # angle(n2, vec_d)
    y = torch.sum(patch_normals * vec_d, dim=-1, keepdim=True)
    x = torch.cross(patch_normals, vec_d, dim=-1)
    x = torch.sqrt(torch.sum(x ** 2, dim=-1, keepdim=True))
    angle2 = torch.atan2(x, y) / np.pi

    # angle(n1, n2)
    y = torch.sum(point_normals * patch_normals, dim=-1, keepdim=True)
    x = torch.cross(point_normals, patch_normals, dim=-1)
    x = torch.sqrt(torch.sum(x ** 2, dim=-1, keepdim=True))
    angle3 = torch.atan2(x, y) / np.pi

    ppf = torch.cat([d, angle1, angle2, angle3], dim=-1) #[n, samples, 4]
    return ppf

def xyz2rotinv(new_xyz, grouped_xyz, radius=None, mask=None, sigma_d=None, factor_a = None, k = 0.3):
    # new_xyz: [B, M, 3]
    # grouped_xyz: [B, M, nsample, 3]
    # mask: [B, M, nsample] 0 or 1

    batch = grouped_xyz.shape[0]
    n_points = grouped_xyz.shape[1]
    nsample = grouped_xyz.shape[2]

    reference_vector_tile = torch.unsqueeze(new_xyz, dim=2).repeat(1, 1 ,nsample, 1)
    neighbor_reference_vector = reference_vector_tile - grouped_xyz
    neighbor_reference_dist = torch.norm(neighbor_reference_vector, dim=-1, keepdim=True)

    reference_vector_norm = torch.norm(new_xyz, dim=-1, keepdim=True) # B, N, 1

    # calculate neighbor centroid
    if mask is not None:
        # basic centroid caculation
        n_neighbors = torch.sum(mask, dim=2) # [B, M]
        centroid_xyz = torch.sum((grouped_xyz * mask.unsqueeze(3).repeat(1,1,1,3)), dim=2) / n_neighbors.unsqueeze(2).repeat(1,1,3) # [B, N, 3]

    else:
        centroid_xyz = torch.mean(grouped_xyz, dim=2)  # [B, N, 3]
    # TODO find this better center finding
    # centroid_xyz = get_robust_centroid(grouped_xyz)  # [B, N, 3]

    reference_vector_unit = new_xyz / (reference_vector_norm + 0.0001)  # [B, N, 3]

    if radius is None:
        radius = 0.5 / k

    new_xyz_padded = torch.cat([new_xyz.squeeze(0), torch.zeros_like(new_xyz.squeeze(0)[:1, :])], 0)
    new_neighb_index = radius_search(new_xyz.squeeze(0).cpu(), new_xyz.squeeze(0).cpu(), torch.tensor([n_points]), torch.tensor([n_points]), radius*k, -1 ) # [M, n_sample]
    new_neighbs = index_select(new_xyz_padded, new_neighb_index.to(new_xyz.device), dim=0).unsqueeze(0) # [B, M, nsample, 3]
    new_neighbor_mask = (new_neighb_index != new_xyz.shape[0]).int().unsqueeze(0).to(new_xyz.device) # [B, M, K]
    
    new_n_neighbors = torch.sum(new_neighbor_mask, dim=2) # [B, M]
    new_centroid_xyz = torch.sum((new_neighbs * new_neighbor_mask.unsqueeze(-1)), dim=2) / new_n_neighbors.unsqueeze(-1) # [B, N, 3]

    inter_xyz = new_centroid_xyz

    # if radius is None:
    #     # KNN
    #     knn_n = 3

    #     dist_map = torch.sqrt(pairwise_distance(new_xyz, new_xyz))
    #     knn_indices = dist_map.topk(k=knn_n + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
    #     knn_indices = knn_indices.unsqueeze(3).expand(batch, n_points, knn_n, 3)  # (B, N, k, 3)
    #     expanded_points = new_xyz.unsqueeze(1).expand(batch, n_points, n_points, 3)  # (B, N, N, 3)
    #     knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
    #     new_centroid_xyz = torch.mean(knn_points, dim=2)

    #     inter_xyz = new_centroid_xyz
    # else:
    #     new_xyz_padded = torch.cat([new_xyz.squeeze(0), torch.zeros_like(new_xyz.squeeze(0)[:1, :])], 0)
    #     new_neighb_index = radius_search(new_xyz.squeeze(0).cpu(), new_xyz.squeeze(0).cpu(), torch.tensor([n_points]), torch.tensor([n_points]), radius*k, -1 ) # [M, n_sample]
    #     new_neighbs = index_select(new_xyz_padded, new_neighb_index.to(new_xyz.device), dim=0).unsqueeze(0) # [B, M, nsample, 3]
    #     new_neighbor_mask = (new_neighb_index != new_xyz.shape[0]).int().unsqueeze(0).to(new_xyz.device) # [B, M, K]
        
    #     new_n_neighbors = torch.sum(new_neighbor_mask, dim=2) # [B, M]
    #     new_centroid_xyz = torch.sum((new_neighbs * new_neighbor_mask.unsqueeze(-1)), dim=2) / new_n_neighbors.unsqueeze(-1) # [B, N, 3]

    #     inter_xyz = new_centroid_xyz

    # # KNN
    # knn_n = 3

    # dist_map = torch.sqrt(pairwise_distance(new_xyz, new_xyz))
    # knn_indices = dist_map.topk(k=knn_n + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
    # knn_indices = knn_indices.unsqueeze(3).expand(batch, n_points, knn_n, 3)  # (B, N, k, 3)
    # expanded_points = new_xyz.unsqueeze(1).expand(batch, n_points, n_points, 3)  # (B, N, N, 3)
    # knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
    # new_centroid_xyz = torch.mean(knn_points, dim=2)

    # inter_xyz = new_centroid_xyz




    # # prepare features of center point
    # centroid_reference_vector = new_xyz - centroid_xyz
    # centroid_reference_dist = torch.norm(centroid_reference_vector, dim=-1, keepdim=True)  # [B, N, 1]

    # centroid_inter_vector = inter_xyz - centroid_xyz
    # centroid_inter_dist = torch.norm(centroid_inter_vector, dim=-1, keepdim=True)  # [B, N, 1]
    # # dot_product = torch.sum(torch.mul(centroid_reference_vector, centroid_inter_vector), dim=-1, keepdim=True)
    # # reference_centroid_inter_angle = dot_product / (centroid_reference_dist * centroid_inter_dist + 0.000001)
    # sin_values = torch.linalg.norm(torch.cross(centroid_reference_vector, centroid_inter_vector, dim=-1), dim=-1)  # (B, N)
    # cos_values = torch.sum(centroid_reference_vector * centroid_inter_vector, dim=-1)  # (B, N)
    # reference_centroid_inter_angle = torch.atan2(sin_values, cos_values).unsqueeze(2)  # (B, N, 1)

    # inter_reference_vector = new_xyz - inter_xyz
    # inter_centroid_vector = centroid_xyz - inter_xyz
    # # dot_product = torch.sum(torch.mul(inter_reference_vector, inter_centroid_vector), dim=-1, keepdim=True)
    # # reference_inter_centroid_angle = dot_product / (radius * centroid_inter_dist + 0.000001)
    # sin_values = torch.linalg.norm(torch.cross(inter_reference_vector, inter_centroid_vector, dim=-1), dim=-1)  # (B, N)
    # cos_values = torch.sum(inter_reference_vector * inter_centroid_vector, dim=-1)  # (B, N)
    # reference_inter_centroid_angle = torch.atan2(sin_values, cos_values).unsqueeze(2)  # (B, N, 1)

    # center_point_features = torch.cat([reference_vector_norm, centroid_reference_dist, centroid_inter_dist,
    #                                    reference_centroid_inter_angle, reference_inter_centroid_angle],
    #                                   dim=-1)  # [B, N, 5]
                                    
    # if sigma_d is not None and factor_a is not None:
    #     center_point_features[..., :3] = center_point_features[..., :3] / sigma_d
    #     center_point_features[..., 3:] = center_point_features[..., 3:] * factor_a

    # center_point_features_tile = torch.unsqueeze(center_point_features, dim=2).repeat(1, 1, nsample, 1)  # [B, N, K, 4]

    # prepare features of neighbor points
    centroid_xyz_tile = torch.unsqueeze(centroid_xyz, dim=2).repeat(1, 1 ,nsample, 1)
    neighbor_centroid_vector = centroid_xyz_tile - grouped_xyz
    inter_pts = torch.unsqueeze(inter_xyz, dim=2).repeat(1, 1 ,nsample, 1)
    neighbor_inter_vector = inter_pts - grouped_xyz

    neighbor_centroid_dist = torch.norm(neighbor_centroid_vector, dim=-1, keepdim=True)
    neighbor_inter_dist = torch.norm(neighbor_inter_vector, dim=-1, keepdim=True)

    dot_product = torch.sum(torch.mul(neighbor_centroid_vector, neighbor_reference_vector), dim=-1, keepdim=True)
    centroid_neighbor_reference_angle = dot_product / (neighbor_centroid_dist *
                                                       neighbor_reference_dist + 0.000001)
    sin_values = torch.linalg.norm(torch.cross(neighbor_centroid_vector, neighbor_reference_vector, dim=-1), dim=-1)  # (B, N, N)
    cos_values = torch.sum(neighbor_centroid_vector * neighbor_reference_vector, dim=-1)  # (B, N, N)
    centroid_neighbor_reference_angle = torch.atan2(sin_values, cos_values).unsqueeze(3)  # (B, N, N, 1)

    # dot_product = torch.sum(torch.mul(neighbor_reference_vector, neighbor_inter_vector), dim=-1, keepdim=True)
    # reference_neighbor_inter_angle = dot_product / (neighbor_reference_dist *
    #                                                 neighbor_inter_dist + 0.000001)
    sin_values = torch.linalg.norm(torch.cross(neighbor_reference_vector, neighbor_inter_vector, dim=-1), dim=-1)  # (B, N, N)
    cos_values = torch.sum(neighbor_reference_vector * neighbor_inter_vector, dim=-1)  # (B, N, N)
    reference_neighbor_inter_angle = torch.atan2(sin_values, cos_values).unsqueeze(3)  # (B, N, N, 1)

    # dot_product = torch.sum(torch.mul(neighbor_inter_vector, neighbor_centroid_vector), dim=-1, keepdim=True)
    # inter_neighbor_centroid_angle = dot_product / (neighbor_inter_dist *
    #                                                neighbor_centroid_dist + 0.000001)
    sin_values = torch.linalg.norm(torch.cross(neighbor_inter_vector, neighbor_centroid_vector, dim=-1), dim=-1)  # (B, N, N)
    cos_values = torch.sum(neighbor_inter_vector * neighbor_centroid_vector, dim=-1)  # (B, N, N)
    inter_neighbor_centroid_angle = torch.atan2(sin_values, cos_values).unsqueeze(3)  # (B, N, N, 1)

    #################### calculate angle ####################
    reference_plane_params = get_plane_equation(inter_pts, reference_vector_tile, centroid_xyz_tile)  # [B, N, K, 4]
    reference_normal_vector = reference_plane_params[:, :, :, :3]
    # reference_normal_length = tf.norm(reference_normal_vector, axis=-1, keepdim=True)  # [B, N, K, 1]

    neighbor_plane_params = get_plane_equation(inter_pts, reference_vector_tile, grouped_xyz)
    neighbor_normal_vector = neighbor_plane_params[:, :, :, :3]
    # neighbor_normal_length = tf.norm(neighbor_normal_vector, axis=-1, keepdim=True)  # [B, N, K, 1]

    # dot_product = torch.sum(torch.mul(reference_normal_vector, neighbor_normal_vector), dim=-1, keepdim=True)
    # # cos_plane_angle = dot_product / (reference_normal_length * neighbor_normal_length + 0.000001)
    # cos_plane_angle = dot_product
    # plane_angle = torch.acos(cos_plane_angle)  # [B, N, K, 1]  in [0, pi] 

    # pos_state = torch.sum(torch.mul(reference_normal_vector, -neighbor_reference_vector), dim=-1, keepdim=True)
    # pos_state = torch.sign(pos_state)   # [B, N, K, 1]
    # plane_angle_direction = plane_angle * pos_state  # [0, pi)
    # # # sin_plane_angle = tf.sin(plane_angle_direction)
    # #
    # angle = torch.cos(0.25*plane_angle_direction) - torch.sin(0.25*plane_angle_direction) - 0.75
    # angle = plane_angle_direction/math.pi
    # angle = tf.sin(plane_angle_direction/2.0)

    sin_values = torch.linalg.norm(torch.cross(reference_normal_vector, neighbor_normal_vector, dim=-1), dim=-1)  # (B, N, N)
    cos_values = torch.sum(reference_normal_vector * neighbor_normal_vector, dim=-1)  # (B, N, N)
    angle = torch.atan2(sin_values, cos_values).unsqueeze(3)  # (B, N, N, 1)

    ###############################################################

    neighbor_point_features = torch.cat([neighbor_centroid_dist, neighbor_reference_dist, neighbor_inter_dist,
                                         centroid_neighbor_reference_angle, reference_neighbor_inter_angle,
                                         inter_neighbor_centroid_angle, angle], dim=-1)  # [B, N, K, 6]

    if sigma_d is not None and factor_a is not None:
        neighbor_point_features[..., :3] = neighbor_point_features[..., :3] / sigma_d
        neighbor_point_features[..., 3:] = neighbor_point_features[..., 3:] * factor_a

    # rotinv_features = torch.cat([center_point_features_tile, neighbor_point_features], dim=-1)

    # print(torch.isnan(center_point_features).any())
    # print(torch.isnan(neighbor_point_features).any())

    # return center_point_features, neighbor_point_features, rotinv_features # [B, N, 4], [B, N, K, 7], [B, N, K, 11]

    return neighbor_point_features #[B, N, K, 7]

def get_plane_equation(p1, p2, p3):
    # p1 (B, N, K, 3)
    # return: (B, N, K, 4)
    p1p2 = p2-p1
    p2p3 = p3-p2
    normal = torch.cross(p1p2, p2p3)
    normal_length = torch.norm(normal, dim=-1, keepdim=True)  # [B, N, K, 1]
    normal = normal / (normal_length + 0.00001)
    plane_a = normal[:, :, :, 0]
    plane_b = normal[:, :, :, 1]
    plane_c = normal[:, :, :, 2]

    x1 = p1[:, :, :, 0]
    y1 = p1[:, :, :, 1]
    z1 = p1[:, :, :, 2]
    plane_d = -1.0*(plane_a*x1+plane_b*y1+plane_c*z1)

    plane_params = torch.cat([
        plane_a.unsqueeze(-1),
        plane_b.unsqueeze(-1),
        plane_c.unsqueeze(-1),
        plane_d.unsqueeze(-1)
    ], dim=-1)

    return plane_params

def get_robust_centroid(input):
    # input: [B, N, K, 3]
    batch_size = input.shape[0].value
    point_num = input.shape[1].value
    neighbor_size = input.shape[2].value
    subset_size = torch.round(neighbor_size * 0.9).to(torch.int32)

    centroid_list = []
    sample_num = 10  #10  #5
    sample_num_selected = int(sample_num * 0.7)
    for i in range(sample_num):
        # subset = tf.py_func(generate_subset, [input, neighbor_size, subset_size], tf.float32)  # [B, N, K*0.9, 3]
        input_transpose = input.permute(2, 1, 0, 3)  # [K, N, B, 3]
        perm_indices = torch.randperm(input_transpose.shape[0])
        input_transpose_shuffle = input_transpose[perm_indices]
        subset_transpose = input_transpose_shuffle[:subset_size]
        subset = subset_transpose.permute(2, 1, 0, 3)
        centroid = torch.mean(subset, dim=2, keepdim=True)  # [B, N, 1, 3]
        centroid_list.append(centroid)
    centroid_list = torch.cat(centroid_list, dim=2)  # [B, N, 5, 3]

    centroid_list_transpose = centroid_list.permute(0, 1, 3, 2)
    inner = torch.matmul(centroid_list, centroid_list_transpose)  # [B, N, 5, 5]

    centroid_list_square = torch.sum(centroid_list**2, dim=-1, keepdim=True)  # [B, N, 5, 1]
    centroid_list_square_transpose = centroid_list_square.permute(0, 1, 3, 2)

    pairwise_dist = centroid_list_square + centroid_list_square_transpose - 2 * inner  # [B, N, 5, 5]
    pairwise_dist_sum = torch.sum(pairwise_dist, dim=-1)  # [B, N, 5]

    sorted_values, sorted_indices = torch.topk(pairwise_dist_sum, sample_num, dim=-1)
    sorted_indices_selected = sorted_indices[:, :, sample_num_selected:]  # [B, N, P]

    # group
    flattened_centroid = torch.reshape(centroid_list, [-1, 3]) # B * N * 5, 3
    indices_reshape = torch.reshape(sorted_indices_selected, [batch_size*point_num, -1]) # B * N, P
    offset = torch.expand_dims(torch.range(0, batch_size*point_num) * sample_num, 1)
    flattened_indices = torch.reshape(indices_reshape + offset, [-1])
    selected_rows = torch.index_select(flattened_centroid, dim=0, index=flattened_indices)
    centroid_selected = torch.reshape(selected_rows, [batch_size, point_num, -1, 3])  # [B, N, P, 3]

    centroid_avg = torch.mean(centroid_selected, dim=2)  # [B, N, 3]

    return centroid_avg

# def get_masked_robust_centroid(input, mask):
#     # input: [N, K, 3]
#     # mask: [N, K] int

#     point_num = input.shape[0]
#     neighbor_size = torch.sum(mask, dim=1) # N original:int
#     subset_size = torch.round(neighbor_size * 0.8).int() # N original:int

#     centroid_list = []
#     sample_num = 10  #10  #5
#     sample_num_ignored = int(sample_num * 0.7) # 7

#     for i in range(sample_num):
#         centroids = []
#         for j in range(point_num):
#             neighbors = input[j]
#             neighbors = neighbors[:neighbor_size[j]] # M, 3
#             indices = torch.randperm(subset_size[j])
#             sampled_neighbors = neighbors[indices] # S, 3
#             centroids.append(torch.mean(sampled_neighbors, dim=0))
    
#         centroid_list.append(torch.stack(centroids, dim=0).unsqueeze(1))

#     centroid_list = torch.cat(centroid_list, dim=1) # tensor: N, 10, 3

#     centroid_list_transpose = centroid_list.permute(0, 2, 1) # tensor: N, 3, 10
#     inner = torch.matmul(centroid_list, centroid_list_transpose)  # [N, 10, 10]

#     centroid_list_square = torch.sum(centroid_list**2, dim=-1, keepdim=True)  # [N, 10, 1]
#     centroid_list_square_transpose = centroid_list_square.permute(0, 2, 1) # [N, 1, 10]

#     pairwise_dist = centroid_list_square + centroid_list_square_transpose - 2 * inner  # [N, 10, 10]
#     pairwise_dist_sum = torch.sum(pairwise_dist, dim=-1)  # [N, 10]

#     sorted_values, sorted_indices = torch.topk(pairwise_dist_sum, sample_num, dim=-1) # 排序 [N, 10]
#     sorted_indices_selected = sorted_indices[:, sample_num_ignored:]  # [N, 3]

#     # group
#     centroid_selected = index_select(centroid_list, sorted_indices_selected, dim=1) # [N, P=3, 3]
#     centroid_avg = torch.mean(centroid_selected, dim=1)  # [N, 3]

#     return centroid_avg

