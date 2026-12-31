# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
from peano4.api.solversteps.ActionSet import ActionSet



def get_face_merge_implementation(patch_overlap):
  """
  
  Generic exchange of block-structured halo layers
  
  This routine realises a halo exchange via plain copies. It assumes that the 
  overhead itself is modelled as a patch, where the first dimension of the 
  patch_overlap is actually the "short" dimension, i.e. the direction which 
  indeed overlaps with the two adjacent patches. It has to be a multiple of 2.
  The other remaining dimensions are plain Cartesian overlaps and match the 
  size of the adjacent blocks.

  The generated code calls toolbox::blockstructured::mergeFaceOverlap(), i.e.
  whoever uses it has to include toolbox/blockstructured/Copy.h.
  
  """
  d = {
    "OVERLAP":       int(patch_overlap.dim[0]/2),
    "DOFS_PER_AXIS": int(patch_overlap.dim[1]),
    "UNKNOWNS":      int(patch_overlap.no_of_unknowns)
  }
  
  
  template = """
  ::toolbox::blockstructured::mergeFaceOverlap(
    context, marker,
    {DOFS_PER_AXIS}, {OVERLAP}, {UNKNOWNS},
    neighbour.value, value
  );
"""

  return template.format(**d)


def get_cell_merge_implementation(patch_overlap):
  d = {
    "DOFS_PER_AXIS": int(patch_overlap.dim[1]),
    "UNKNOWNS":      int(patch_overlap.no_of_unknowns)
  }
  
  
  template = """
  switch (context) {{
    case ::peano4::grid::TraversalObserver::SendReceiveContext::BoundaryExchange:
      assertionMsg( false, "should not be called, as cells (on the same level) cannot overlap in Peano" );
      break;
      
    case ::peano4::grid::TraversalObserver::SendReceiveContext::MultiscaleExchange:
      assertionMsg( false, "not implemented yet" );
      break;

    case ::peano4::grid::TraversalObserver::SendReceiveContext::PeriodicBoundaryDataSwap:
      assertionMsg( false, "should never be called" );
      break;
      
    default:
      assertionMsg( false, "not implemented yet" );
      break;
  }}
"""

  return template.format(**d)
