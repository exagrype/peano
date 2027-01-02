# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import argparse
import os

import matplotlib.pyplot as plt

from task_types import read_task_type_names, name_task_type


Colours = [ "#ff0000",
            "#00ff00",
            "#0000ff",
            "#ff00ff",
            "#ffff00",
            "#00ffff",
          ]

Markers = [
            "v",
            "^",
            "x",
            "o",
            "<",
            ">"
          ]

## What the values of a metric mean. The key is a part of the metric's name.
YLabels = {
  "BSPConcurrencyLevel":     "concurrent fork-join tasks",
  "SpawnedFusableTasks":     "tasks per sample",
  "SpawnedTasks":            "tasks per sample",
  "DirectlyInsertFusedTask": "tasks per sample",
  "MapFusedTaskOntoNative":  "tasks per sample",
  "ProcessFusedTaskDirectly":"tasks per sample",
  "SubmitFusedTasks":        "tasks per sample",
  "ProcessOneReadyTask":     "tasks per sample",
  "SizeOfFusableTaskQueue":  "tasks in queue",
  "ProcessFusedTasks":       "tasks per fused batch",
  "mpi wait times":          "wait time [s]",
}


## Explains a metric whose name alone does not. The key is a part of the
## metric's name.
Titles = {
  "ProcessOneReadyTaskFrom": "Pulled out: fusable, but run alone due to an urgent wait, a dependency or a barrier",
}


def get_title(metrics):
  """!

  Title of the plot, i.e. the explanations of the plotted metrics

  ## Arguments:

  @param metrics: [str]
    Column headers of the plotted metrics.

  """
  titles = []
  for metric in metrics:
    for key, title in Titles.items():
      if key in metric and title not in titles:
        titles.append( title )
  return "\n".join(titles)


def get_y_label(metrics):
  """!

  Label of the y axis, which joins the meanings of all plotted metrics

  ## Arguments:

  @param metrics: [str]
    Column headers of the plotted metrics.

  """
  labels = []
  for metric in metrics:
    label = next( (label for key, label in YLabels.items() if key in metric), "value" )
    if label not in labels:
      labels.append( label )
  return ", ".join(labels)


if __name__ == "__main__":
  """!
  
  Script to postprocess statistics outcomes
  
  This script can produce two types of data: a CSV file which contains only
  specific data (it then serves as a filter to a bigger CSV file), or a plot
  of specific data. For the plot, we can either dump data as scatter plot, 
  or we can use historic data. After all, all data are time series, so we
  end up with some kind of step function plot for the latter.
  
  
  """
  parser = argparse.ArgumentParser(description="""
Peano 4 statistics postprocessing

Plotter for statistics over time. The plotter works only for numerical
data dumped as four tuple over time. Use inspect-statistics.py first
to see what the indices of the individual column are and what semantics
they have.

""")
  parser.add_argument("file", help="filename of examine")
  parser.add_argument("-c", 
                      "--columns", 
                      dest="columns", 
                      help="comma-separated list of columns to read (0 equals time stamps and is read always)", 
                      required=True)
  parser.add_argument("-o", 
                      "--output",  
                      dest="output",    
                      help="Pick plot variant", 
                      choices=[ "pdf", "png", "csv" ], 
                      required=True)
  parser.add_argument("-pt", 
                      "--plot-type",  
                      dest="plot_type",    
                      help="Pick plot variant (ignored for csv)", 
                      choices=[ "scatter", "step" ], 
                      required=True)
  parser.add_argument("-minmax", 
                      "--min-max",  
                      dest="minmax",
                      action="store_true",
                      default=False,    
                      help="Write min-max bars" )
  parser.add_argument("-v", 
                      "--verbose",  
                      dest="verbose",
                      action="store_true",
                      default=False,    
                      help="Verbose" )
  args = parser.parse_args()
  
  columns = [ int(x) for x in args.columns.split(",") ]
  print( "Extract columns {}".format(columns) )
  
  names   = read_task_type_names( args.file )
  metrics = []

  if args.output=="pdf" or args.output=="png":    
    plt.clf()

  for column in columns:
    #
    # Every entry of interest is characterised through a time stamp and a 
    # measurement output from Peano. Measureemnt outputs always tell you 
    # the (average) value, the min value, the max value and the number of 
    # samples.
    #
    timestamps = []
    values     = []
    min_values = []
    max_values = []
    samples    = []
  
    #
    # Read input file
    #
    input_file = open( args.file, "r" )
    metric = None
    for line in input_file:
      if metric==None:
        # If metric still equals None, then we are in the very
        # first line, and we use this first line to extract the
        # metric from the input file
        metric = name_task_type( line.split( "," )[column].strip(), names )
        metrics.append( metric )
        print( "parse metric {}".format(metric) )
      elif line.strip()!="":
        time_stamp = float(line.split( "," )[0])
        token      = line.split( "," )[column].strip()
        if len(timestamps)>0 and time_stamp<timestamps[-1]:
          print( "data consistency error for data at {}, as last time stamp had been {}".format(time_stamp,timestamps[-1]) )
        if token!="":
          timestamps.append(time_stamp )
          value = float( token.split("(")[1].split("/")[0])
          values.append( value )
          min_values.append( float( token.split("/")[1])  )
          max_values.append( float( token.split("/")[2])  )
          samples.append( float( token.split("/#")[1].split(")")[0])  )
        elif args.plot_type=="step" and len(timestamps)>0:
          timestamps.append(time_stamp )
          values.append( values[-1] )
          min_values.append( min_values[-1] )
          max_values.append( max_values[-1] )
          samples.append( samples[-1] )
          
    #
    # Dump csv
    #
    if args.verbose:
      print( "dump {} data points for label {}".format(len(timestamps),metric) )    
    if args.output=="csv":
      output_file = open( args.file + "-column-" + str(column) + ".csv", "w" )
      output_file.write( "time, value, min, max, count\n" )
      for data in zip(timestamps,values,min_values,max_values,samples):
        entries_per_row = 5
        for i in range(0,entries_per_row-1):
          output_file.write( str(data[i]) )
          output_file.write( "," )
        output_file.write( str(data[entries_per_row-1]) )
        output_file.write( "\n" )
    if (args.output=="pdf" or args.output=="png") and args.plot_type=="step":
      assert len(timestamps)==len(values)
      colour = columns.index(column) % len(Colours)
      if args.minmax:
        for i in zip(timestamps,min_values,max_values):
          plt.plot( [i[0],i[0]], [i[1],i[2]], color=Colours[colour] )
      plt.plot( timestamps, values, color=Colours[colour], alpha=0.5, label=metric )
    if (args.output=="pdf" or args.output=="png") and args.plot_type=="scatter":
      assert len(timestamps)==len(values)
      colour = columns.index(column) % len(Colours)
      if args.minmax:
        for i in zip(timestamps,min_values,max_values):
          plt.plot( [i[0],i[0]], [i[1],i[2]], color=Colours[colour] )
      plt.scatter( timestamps, values, marker=Markers[colour], color=Colours[colour], alpha=0.5, label=metric )

  plt.rc('legend', fontsize = 6)
  
  if args.output=="pdf" or args.output=="png":
    plt.xlabel( "time [s]" )
    plt.ylabel( get_y_label(metrics) )
    plt.title( get_title(metrics), fontsize = 10 )
  
  if args.output=="pdf":    
    # Below the axes: the names of the metrics and tasks are long
    plt.legend( loc="upper center", bbox_to_anchor=(0.5,-0.12) )
    plt.savefig( args.file + ".pdf", bbox_inches="tight" )
  if args.output=="png":    
    # Below the axes: the names of the metrics and tasks are long
    plt.legend( loc="upper center", bbox_to_anchor=(0.5,-0.12) )
    plt.savefig( args.file + ".png", bbox_inches="tight" )
