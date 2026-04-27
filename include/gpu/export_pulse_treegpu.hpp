#pragma once
#include <iostream>
#include <fstream>
#include <string>
#include <memory>
#include <filesystem>
#include "Logger.h"
#include "enum_defines.hpp"
#include "calc_type_gpu.cuh"
#include "defines_pulse.hpp"

namespace fs = std::filesystem;

/* ================================
   ★ 重要：Pulse_Node_GPU 前方宣言
   ================================ */
template <typename EigenMatType, typename R>
struct Pulse_Node_GPU;


/* ================================
   enum → string
   ================================ */
inline const char* ToString_GPU(Opr_Type t){
    switch(t){
        case Opr_Type::Left:    return "Left";
        case Opr_Type::Right:   return "Right";
        case Opr_Type::Hyper:   return "Hyper";
        case Opr_Type::Unitary: return "Unitary";
        default:                return "Unknown";
    }
}

inline const char* ToString_GPU(Pulse_Type t){
    switch(t){
        case Pulse_Type::IMPULSE_DIRECT: return "IMPULSE_DIRECT";
        default:                         return "Unknown";
    }
}

/* ================================
   Pulse_Info dump
   ================================ */
inline void Dump_Pulse_Info_GPU(
    const std::shared_ptr<Pulse_Info>& info,
    std::ostream& os)
{
    if(!info){
        os << "[NULL Pulse_Info]";
        return;
    }

    os << "OprType=" << ToString_GPU(info->OprType)
       << ", PulseType=" << ToString_GPU(info->PType)
       << ", #Operators=" << info->Pulse_Operator.size()
       << ", Square=" << info->Pulse_Square;
}


/* ================================
   DFS dump
   ================================ */
template <typename EigenMatType, typename R>
void Dump_Pulse_Tree_DFS_GPU(
    const Pulse_Node_GPU<EigenMatType,R>* node,
    std::ostream& os,
    int depth = 0)
{
    for(int i = 0; i < depth; ++i) os << "  ";

    if(depth == 0){
        os << "[ROOT]";
    }else{
        os << "- ";
        if(node->Pinfo){
            Dump_Pulse_Info_GPU(node->Pinfo->OriginalPulseInfo, os);
        }else{
            os << "[NULL]";
        }
    }
    os << "\n";

    for(const auto& child : node->Children){
        Dump_Pulse_Tree_DFS_GPU(child.get(), os, depth + 1);
    }
}

/* ================================
   File output
   ================================ */
template <typename EigenMatType, typename R>
inline void Dump_Pulse_Tree_To_File_GPU(
    const Pulse_Node_GPU<EigenMatType,R>* root,
    const fs::path& output_dir,
    const std::string& filename)
{
    LOG_FUNCTION_CALL();

    if(!root) return;

    fs::create_directories(output_dir);
    fs::path filepath = output_dir / filename;

    std::ofstream ofs(filepath, std::ios::trunc);
    Dump_Pulse_Tree_DFS_GPU(root, ofs);
}

/* ================================
   Console output
   ================================ */
template <typename EigenMatType, typename R>
inline void Dump_Pulse_Tree_To_Console_GPU(
    const Pulse_Node_GPU<EigenMatType,R>* root)
{
    if(root){
        Dump_Pulse_Tree_DFS_GPU(root, std::cout);
    }
}