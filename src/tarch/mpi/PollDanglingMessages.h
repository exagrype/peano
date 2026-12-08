// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/mpi/mpi.h"

#include <string>

#ifdef Parallel
namespace tarch {
  namespace mpi {
    /**
     * Blocking send which serves dangling messages while it waits
     *
     * Message is a DaStGen 2 type with an MPI aspect, i.e. it offers a static
     * send(message, destination, tag, startCommunicationFunctor,
     * waitFunctor, communicator). While the send is pending, the routine
     * keeps answering other ranks' requests through
     * tarch::services::ServiceRepository::receiveDanglingMessages(): two ranks
     * which both wait for each other's blocking messages would otherwise
     * deadlock. It also arms the deadlock time stamps of tarch::mpi::Rank,
     * writes a warning once the send takes too long and shuts down after the
     * time out.
     *
     * The DaStGen 2 aspect peano4.api.dastgen2.MPIAndStorageAspect emits the
     * static sendAndPollDanglingMessages() of every generated class as a call
     * of this routine, so the polling logic exists once and not once per data
     * type.
     *
     * @param message Message to send.
     * @param destination Rank which receives the message.
     * @param tag MPI tag.
     * @param communicator MPI communicator.
     * @param className Name of the message's class, used in warnings and in
     *   the deadlock report only.
     */
    template <class Message>
    void sendAndPollDanglingMessages(
      const Message&     message,
      int                destination,
      int                tag,
      MPI_Comm           communicator,
      const std::string& className
    );

    /**
     * Blocking receive which serves dangling messages while it waits
     *
     * Counterpart of sendAndPollDanglingMessages(): Message has to offer a
     * static receive(message, source, tag, startCommunicationFunctor,
     * waitFunctor, communicator).
     *
     * @param message Message to receive into.
     * @param source Rank which sends the message.
     * @param tag MPI tag.
     * @param communicator MPI communicator.
     * @param className Name of the message's class, used in warnings and in
     *   the deadlock report only.
     */
    template <class Message>
    void receiveAndPollDanglingMessages(
      Message&           message,
      int                source,
      int                tag,
      MPI_Comm           communicator,
      const std::string& className
    );
  } // namespace mpi
} // namespace tarch

#include "PollDanglingMessages.cpph"
#endif
